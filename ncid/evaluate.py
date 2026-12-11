import importlib.metadata
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from ncid.data import DATA_PATH, LABELS, ROOT, digest, read_records, validate

MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def lexical_model() -> Pipeline:
    return Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ])),
        ("classifier", LogisticRegression(C=1, class_weight="balanced", max_iter=2000,
                                          random_state=42)),
    ])


def choose_threshold(y: list[str], probabilities: np.ndarray, classes: np.ndarray) -> dict:
    predicted = classes[probabilities.argmax(axis=1)]
    scores = probabilities.max(axis=1)
    candidates = []
    for threshold in (0.2, 0.3, 0.4, 0.5, 0.6):
        mask = scores >= threshold
        count = int(mask.sum())
        accuracy = float(np.mean(predicted[mask] == np.array(y)[mask])) if count else None
        candidates.append({"threshold": threshold, "accepted": count, "accuracy": accuracy})
    eligible = [r for r in candidates if r["accepted"] >= 6 and r["accuracy"] >= 0.8]
    chosen = max(eligible, key=lambda r: r["accepted"])["threshold"] if eligible else 0.6
    return {"threshold": chosen, "qualified": bool(eligible), "candidates": candidates,
            "warning": "Small validation heuristic; probabilities are not calibrated."}


def summarize(records: list[dict], probabilities: np.ndarray, classes: np.ndarray,
              threshold: float) -> dict:
    truth = [r["labels"][0] for r in records]
    predicted = classes[probabilities.argmax(axis=1)]
    scores = probabilities.max(axis=1)
    accepted = scores >= threshold
    details = []
    for record, label, score in zip(records, predicted, scores, strict=True):
        details.append({"id": record["id"], "text": record["text"],
                        "expected": record["labels"][0], "predicted": str(label),
                        "score": float(score), "language_variety": record["language_variety"],
                        "abstained": bool(score < threshold)})
    slices = {}
    for variety in ("en-NG", "pcm"):
        mask = np.array([r["language_variety"] == variety for r in records])
        slices[variety] = {
            "count": int(mask.sum()),
            "accuracy": float(accuracy_score(np.array(truth)[mask], predicted[mask])),
            "macro_f1": float(f1_score(np.array(truth)[mask], predicted[mask],
                                       labels=list(LABELS), average="macro", zero_division=0)),
        }
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=list(LABELS),
                                   average="macro", zero_division=0)),
        "per_label": classification_report(truth, predicted, labels=list(LABELS),
                                             output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=list(LABELS)).tolist(),
        "confusion_labels": list(LABELS), "language_slices": slices,
        "selective": {
            "threshold": threshold, "coverage": float(accepted.mean()),
            "accepted": int(accepted.sum()),
            "accuracy": float(accuracy_score(np.array(truth)[accepted], predicted[accepted]))
            if accepted.any() else None,
        },
        "errors": [d for d in details if d["expected"] != d["predicted"]],
        "predictions": details,
    }


def run(include_encoder: bool, output: Path) -> dict:
    started = time.monotonic()
    records = read_records()
    validation = validate(records)
    splits = {name: [r for r in records if r["split"] == name]
              for name in ("train", "validation", "test", "challenge")}
    texts = {name: [r["text"] for r in rows] for name, rows in splits.items()}
    train_y = [r["labels"][0] for r in splits["train"]]
    validation_y = [r["labels"][0] for r in splits["validation"]]
    models, probabilities = {}, {}
    majority = DummyClassifier(strategy="most_frequent").fit(texts["train"], train_y)
    models["majority"] = majority
    baseline = lexical_model().fit(texts["train"], train_y)
    models["tfidf"] = baseline
    for name, model in models.items():
        probabilities[name] = {split: model.predict_proba(value) for split, value in texts.items()}
    revision = None
    if include_encoder:
        import torch
        from huggingface_hub import model_info
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(2)
        revision_file = ROOT / "data/encoder-revision.json"
        if revision_file.exists():
            pin = json.loads(revision_file.read_text())
            if pin["model_id"] != MODEL_ID:
                raise ValueError("Encoder model ID differs from locked revision")
            revision = pin["revision"]
        else:
            revision = model_info(MODEL_ID).sha
            revision_file.write_text(json.dumps({"model_id": MODEL_ID, "revision": revision},
                                                indent=2) + "\n")
        encoder = SentenceTransformer(MODEL_ID, revision=revision, device="cpu",
                                      trust_remote_code=False)
        vectors = {split: encoder.encode(value, batch_size=16, normalize_embeddings=True,
                                          show_progress_bar=False)
                   for split, value in texts.items()}
        head = LogisticRegression(C=1, class_weight="balanced", max_iter=2000,
                                  random_state=42).fit(vectors["train"], train_y)
        models["minilm"] = head
        probabilities["minilm"] = {split: head.predict_proba(value)
                                     for split, value in vectors.items()}
    validation_scores = {
        name: float(f1_score(validation_y, model.classes_[probabilities[name]["validation"].argmax(1)],
                            labels=list(LABELS), average="macro", zero_division=0))
        for name, model in models.items()
    }
    candidates = ["tfidf"] + (["minilm"] if include_encoder else [])
    selected = max(candidates, key=lambda name: validation_scores[name])
    threshold = choose_threshold(validation_y, probabilities[selected]["validation"],
                                 models[selected].classes_)
    output.mkdir(parents=True, exist_ok=True)
    selection = {"selected": selected, "validation_macro_f1": validation_scores,
                 "abstention": threshold, "dataset_sha256": digest(DATA_PATH),
                 "encoder": {"model_id": MODEL_ID, "revision": revision} if revision else None}
    (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    report = {
        "dataset_sha256": digest(DATA_PATH), "validation": validation,
        "selection": selection, "models": {},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "lock_sha256": digest(ROOT / "uv.lock"),
                        "source_sha256": {name: digest(ROOT / "ncid" / name)
                                          for name in ("data.py", "evaluate.py")},
                        "packages": {name: importlib.metadata.version(name)
                                     for name in (["numpy", "scikit-learn", "fastapi"] +
                                                  (["sentence-transformers", "torch", "transformers",
                                                    "huggingface-hub"] if include_encoder else []))}},
        "limitations": [
            "Collated and reviewed by a single author; independent multi-annotator agreement is not yet measured.",
            "Test scenarios are group-held-out but come from the same collation batch.",
            "Small balanced pilot results do not estimate broad production performance.",
            "Multi-intent detection is not supported by this single-label classifier.",
        ],
    }
    for name, model in models.items():
        result = {split: summarize(splits[split], probabilities[name][split], model.classes_,
                                   threshold["threshold"])
                  for split in ("validation", "test")}
        predicted = model.classes_[probabilities[name]["challenge"].argmax(1)]
        result["challenge"] = {
            "metric": "top_one_membership_not_multilabel_recall",
            "count": len(predicted),
            "top_one_membership": float(np.mean([
                pred in row["labels"] for pred, row in zip(predicted, splits["challenge"], strict=True)
            ])),
            "predictions": [{"id": row["id"], "labels": row["labels"], "predicted": str(pred)}
                            for pred, row in zip(predicted, splits["challenge"], strict=True)],
        }
        report["models"][name] = result
    report["elapsed_seconds"] = time.monotonic() - started
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    joblib.dump({"model": models[selected], "selection": selection}, artifacts / "demo.joblib")
    joblib.dump({"model": baseline, "selection": {**selection, "selected": "tfidf"}},
                artifacts / "baseline.joblib")
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    result = run(args.encoder, args.output)
    print(json.dumps({"selection": result["selection"], "test": {
        name: {metric: value["test"][metric] for metric in ("accuracy", "macro_f1")}
        for name, value in result["models"].items()}}, indent=2))
