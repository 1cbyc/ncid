import argparse
import importlib.metadata
import json
import platform
import re
import signal
import time
from pathlib import Path

import joblib
import numpy as np
from jsonschema import Draft202012Validator
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from ncid.data import LABELS, ROOT, digest, read_records
from ncid.evaluate import lexical_model, summarize

EXPERIMENT_ROOT = ROOT / "artifacts" / "experiments"


def new_directory(path: Path) -> Path:
    path = path.resolve()
    if not path.is_relative_to(EXPERIMENT_ROOT.resolve()) or path == EXPERIMENT_ROOT.resolve():
        raise ValueError("Experiment directories must be inside artifacts/experiments")
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def check_records(rows: list[dict], schema: dict) -> list[dict]:
    validator = Draft202012Validator(schema)
    ids, texts, groups = set(), set(), {}
    for row in rows:
        validator.validate(row)
        if row["split"] not in {"train", "validation"} or len(row["labels"]) != 1:
            raise ValueError("Only single-label train/validation inputs are permitted")
        normalized = " ".join(re.findall(r"\w+", row["text"].casefold()))
        if row["id"] in ids or normalized in texts:
            raise ValueError("Duplicate input ID or normalized text")
        ids.add(row["id"])
        texts.add(normalized)
        group = row["scenario_group"]
        if group in groups and groups[group] != row["split"]:
            raise ValueError("Scenario group crosses splits")
        groups[group] = row["split"]
    for split in ("train", "validation"):
        if {r["labels"][0] for r in rows if r["split"] == split} != set(LABELS):
            raise ValueError(f"Missing label coverage: {split}")
    matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(
        [r["text"] for r in rows])
    similarity = (matrix @ matrix.T).toarray()
    warnings = []
    for i, j in zip(*np.where(np.triu(similarity, 1) >= 0.65), strict=True):
        if rows[i]["split"] == rows[j]["split"]:
            continue
        if similarity[i, j] >= 0.90:
            raise ValueError("Near-duplicate leakage across splits")
        warnings.append({"left": rows[i]["id"], "right": rows[j]["id"],
                         "similarity": float(similarity[i, j])})
    return warnings


def prepare(output: Path) -> dict:
    rows = [r for r in read_records() if r["split"] in {"train", "validation"}]
    schema = json.loads((ROOT / "data/schema.json").read_text())
    warnings = check_records(rows, schema)
    output = new_directory(output)
    for split in ("train", "validation"):
        (output / f"{split}.jsonl").write_text("".join(
            json.dumps(r, ensure_ascii=False) + "\n" for r in rows if r["split"] == split))
    write_json(output / "schema.json", schema)
    manifest = {
        "version": 1, "purpose": "synthetic_unreviewed_pipeline_smoke",
        "allowed_splits": ["train", "validation"],
        "source_dataset_sha256": digest(ROOT / "data/pilot.jsonl"),
        "encoder": json.loads((ROOT / "data/encoder-revision.json").read_text()),
        "files": {name: digest(output / name)
                  for name in ("train.jsonl", "validation.jsonl", "schema.json")},
        "cross_split_similarity_warnings": warnings,
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def load_inputs(folder: Path) -> tuple[dict, list[dict]]:
    manifest = json.loads((folder / "manifest.json").read_text())
    expected = {"train.jsonl", "validation.jsonl", "schema.json"}
    if (manifest.get("version") != 1
            or manifest.get("purpose") != "synthetic_unreviewed_pipeline_smoke"
            or manifest.get("allowed_splits") != ["train", "validation"]
            or set(manifest.get("files", {})) != expected):
        raise ValueError("Invalid input manifest")
    for name, sha in manifest["files"].items():
        if (folder / name).is_symlink() or digest(folder / name) != sha:
            raise ValueError(f"Input hash mismatch or symlink: {name}")
    pin = manifest["encoder"]
    if (pin["model_id"] != "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            or not re.fullmatch(r"[0-9a-f]{40}", pin["revision"])):
        raise ValueError("Expected immutable MiniLM revision")
    rows = []
    for split in ("train", "validation"):
        batch = read_records(folder / f"{split}.jsonl")
        if any(r["split"] != split for r in batch):
            raise ValueError("Record split differs from input file")
        rows.extend(batch)
    check_records(rows, json.loads((folder / "schema.json").read_text()))
    return manifest, rows


def run(inputs: Path, output: Path, mode: str, device: str, seed: int) -> dict:
    if mode not in {"lexical", "encoder-smoke"} or device not in {"cpu", "cuda"}:
        raise ValueError("Unsupported mode or device")
    started = time.monotonic()
    manifest, rows = load_inputs(inputs)
    output = new_directory(output)
    lock = ROOT / ("requirements.lock" if device == "cuda" else "uv.lock")
    if device == "cuda" and not lock.exists():
        lock = ROOT / "training/cuda/requirements.lock"
    report = {
        "purpose": manifest["purpose"], "input_manifest_sha256": digest(inputs / "manifest.json"),
        "inputs": manifest, "mode": mode, "device": device, "seed": seed,
        "limitations": ["Synthetic, human-unreviewed pipeline evidence only.",
                        "No test or challenge evaluation; no model selection or promotion.",
                        "Scores are uncalibrated; no abstention threshold is selected."],
        "source_sha256": {name: digest(ROOT / "ncid" / name)
                          for name in ("experiment.py", "finetune.py", "evaluate.py", "data.py")},
        "dependency_lock_sha256": digest(lock),
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "packages": {p: importlib.metadata.version(p)
                                     for p in ("numpy", "scikit-learn", "joblib")}},
        "models": {},
    }
    write_json(output / "run-config.json", {k: v for k, v in report.items() if k != "models"})
    train = [r for r in rows if r["split"] == "train"]
    validation = [r for r in rows if r["split"] == "validation"]
    texts = [r["text"] for r in train]
    labels = [r["labels"][0] for r in train]
    valid_texts = [r["text"] for r in validation]
    for name, model in (("majority", DummyClassifier(strategy="most_frequent")),
                        ("tfidf", lexical_model())):
        model.fit(texts, labels)
        probabilities = model.predict_proba(valid_texts)
        report["models"][name] = summarize(validation, probabilities, model.classes_, 0.0)
        joblib.dump(model, output / f"{name}.joblib")
        reloaded = joblib.load(output / f"{name}.joblib")
        np.testing.assert_allclose(reloaded.predict_proba(valid_texts), probabilities, atol=1e-7)
    if mode == "encoder-smoke":
        import torch
        from sentence_transformers import SentenceTransformer

        from ncid.finetune import smoke
        torch.set_num_threads(2)
        encoder = SentenceTransformer(model_name_or_path=manifest["encoder"]["model_id"], revision=manifest["encoder"]["revision"], device=device, local_files_only=True, trust_remote_code=False)
        vectors = encoder.encode(texts, batch_size=16, normalize_embeddings=True)
        valid_vectors = encoder.encode(valid_texts, batch_size=16, normalize_embeddings=True)
        head = LogisticRegression(C=1, class_weight="balanced", max_iter=2000,
                                  random_state=seed).fit(vectors, labels)
        report["models"]["frozen_minilm"] = summarize(
            validation, head.predict_proba(valid_vectors), head.classes_, 0.0)
        joblib.dump(head, output / "frozen-head.joblib")
        del encoder
        report["fine_tuning"] = smoke(train, validation, manifest["encoder"], output,
                                       device=device, seed=seed)
        report["environment"]["packages"].update({p: importlib.metadata.version(p)
            for p in ("torch", "transformers", "sentence-transformers")})
    report["elapsed_seconds"] = time.monotonic() - started
    write_json(output / "report.json", report)
    write_json(output / "files.json", {str(p.relative_to(output)): digest(p)
               for p in sorted(output.rglob("*")) if p.is_file()})
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--output", required=True, type=Path)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--inputs", required=True, type=Path)
    run_parser.add_argument("--output", required=True, type=Path)
    run_parser.add_argument("--mode", choices=("lexical", "encoder-smoke"), required=True)
    run_parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run_parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.output)
    else:
        def expired(signum, frame):
            raise TimeoutError("Experiment exceeded its one-hour process deadline")

        signal.signal(signal.SIGALRM, expired)
        signal.alarm(3600)
        try:
            result = run(args.inputs, args.output, args.mode, args.device, args.seed)
        finally:
            signal.alarm(0)
    print(json.dumps({"output": str(args.output), "purpose": result["purpose"]}))


if __name__ == "__main__":
    main()
