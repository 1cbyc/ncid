import gc
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from ncid.data import LABELS
from ncid.evaluate import summarize


def state_hash(module: torch.nn.Module) -> str:
    sha = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        sha.update(name.encode())
        sha.update(value.detach().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


class IntentModel(torch.nn.Module):
    def __init__(self, pin: dict, device: str, source: Path | None = None):
        super().__init__()
        self.encoder = SentenceTransformer(
            str(source) if source else pin["model_id"],
            revision=None if source else pin["revision"], device=device,
            local_files_only=True, trust_remote_code=False)
        self.encoder.max_seq_length = 128
        self.head = torch.nn.Linear(self.encoder.get_sentence_embedding_dimension(), len(LABELS))
        self.to(device)

    def forward(self, texts: list[str]) -> torch.Tensor:
        features = {k: v.to(self.head.weight.device) if isinstance(v, torch.Tensor) else v
                    for k, v in self.encoder.tokenize(texts).items()}
        return self.head(self.encoder(features)["sentence_embedding"])


def smoke(train: list[dict], validation: list[dict], pin: dict, output: Path,
          device: str, seed: int) -> dict:
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    groups = {min(r["scenario_group"] for r in train if r["labels"] == [label])
              for label in LABELS}
    subset = [r for r in train if r["scenario_group"] in groups]
    generator = torch.Generator().manual_seed(seed)
    batches = [torch.randperm(len(subset), generator=generator)[:4].tolist() for _ in range(10)]
    targets = [LABELS.index(r["labels"][0]) for r in subset]
    deadline = time.monotonic() + 1800
    started = time.monotonic()

    def create():
        torch.manual_seed(seed)
        model = IntentModel(pin, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        return model, optimizer, scheduler

    def fit(model, optimizer, scheduler, start, end):
        model.train()
        losses = []
        for step in range(start, end):
            if time.monotonic() >= deadline:
                raise TimeoutError("Training exceeded 30 minutes")
            ids = batches[step]
            optimizer.zero_grad(set_to_none=True)
            logits = model([subset[i]["text"] for i in ids])
            loss = torch.nn.functional.cross_entropy(
                logits, torch.tensor([targets[i] for i in ids], device=device))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach().cpu()))
        return losses

    def predict(model):
        model.eval()
        with torch.no_grad():
            return torch.cat([model([r["text"] for r in validation[i:i + 4]]).softmax(-1)
                              for i in range(0, len(validation), 4)]).cpu().numpy()

    model, optimizer, scheduler = create()
    initial = state_hash(model.encoder)
    losses = fit(model, optimizer, scheduler, 0, 10)
    reference = predict(model)
    final = state_hash(model.encoder)
    if initial == final:
        raise AssertionError("Encoder parameters did not change")
    del model, optimizer, scheduler
    gc.collect()

    model, optimizer, scheduler = create()
    fit(model, optimizer, scheduler, 0, 5)
    checkpoint = {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else [],
        "sampler": {"batches": batches, "next_step": 5}, "seed": seed,
    }
    checkpoint_path = output / "step-5.pt"
    temporary = output / "step-5.partial"
    torch.save(checkpoint, temporary)
    temporary.replace(checkpoint_path)
    del checkpoint, model, optimizer, scheduler
    gc.collect()

    model, optimizer, scheduler = create()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    batches = checkpoint["sampler"]["batches"]
    torch.set_rng_state(checkpoint["torch_rng"])
    if device == "cuda":
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    fit(model, optimizer, scheduler, checkpoint["sampler"]["next_step"], 10)
    resumed = predict(model)
    np.testing.assert_allclose(reference, resumed, atol=1e-6, rtol=0)
    resumed_hash = state_hash(model.encoder)
    model.encoder.save(str(output / "encoder"), safe_serialization=True)
    torch.save(model.head.state_dict(), output / "head.pt")
    (output / "model.json").write_text(json.dumps({
        "labels": list(LABELS), "encoder_origin": pin, "pooling": "mean",
        "max_length": 128, "head": "linear", "scores": "uncalibrated",
        "purpose": "synthetic_unreviewed_pipeline_smoke",
    }, indent=2) + "\n")
    del checkpoint, model, optimizer, scheduler
    gc.collect()

    reloaded = IntentModel(pin, device, output / "encoder")
    reloaded.head.load_state_dict(torch.load(output / "head.pt", weights_only=True,
                                              map_location="cpu"))
    reload_predictions = predict(reloaded)
    np.testing.assert_allclose(resumed, reload_predictions, atol=1e-6, rtol=0)
    result = {
        "steps_per_trajectory": 10, "checkpoint_step": 5, "seed": seed,
        "batch_size": 4, "learning_rate": 2e-5, "max_length": 128,
        "training_ids": [r["id"] for r in subset], "losses": losses,
        "initial_encoder_sha256": initial, "final_encoder_sha256": final,
        "resumed_encoder_sha256": resumed_hash,
        "resume_max_abs_difference": float(np.abs(reference - resumed).max()),
        "reload_max_abs_difference": float(np.abs(resumed - reload_predictions).max()),
        "tolerance": 1e-6, "elapsed_seconds": time.monotonic() - started,
        "process_maxrss_native_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "validation": summarize(validation, resumed, np.array(LABELS), 0.0),
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
    }
    return result
