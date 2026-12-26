import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from ncid.data import LABELS, ROOT, digest, read_records
from ncid.data_v2 import V2_COMBINED_PATH
from ncid.modeling import (
    MultiLabelIntentClassifier,
    TemperatureScaler,
    expected_calibration_error,
    multiclass_brier_score,
)

BENCHMARK_REPORT_PATH = ROOT / "reports/v0.2-benchmark.json"


def _tfidf_union() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])


def build_candidate_models() -> dict[str, Pipeline | DummyClassifier]:
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "tfidf_logreg": Pipeline([
            ("features", _tfidf_union()),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)),
        ]),
        "tfidf_cnb": Pipeline([
            ("features", _tfidf_union()),
            ("classifier", ComplementNB(alpha=0.5)),
        ]),
        "tfidf_sgd_log": Pipeline([
            ("features", _tfidf_union()),
            ("classifier", SGDClassifier(
                loss="log_loss", class_weight="balanced", max_iter=2000, random_state=42, alpha=1e-4,
            )),
        ]),
        "tfidf_calibrated_svc": Pipeline([
            ("features", _tfidf_union()),
            ("classifier", CalibratedClassifierCV(
                LinearSVC(class_weight="balanced", random_state=42), cv=3, method="sigmoid",
            )),
        ]),
    }


def bootstrap_ci(
    y_true: list[str],
    y_pred: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    truth_arr = np.array(y_true)
    f1s = np.empty(n_resamples, dtype=float)
    accs = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        t_s = truth_arr[idx]
        p_s = y_pred[idx]
        accs[i] = accuracy_score(t_s, p_s)
        f1s[i] = f1_score(t_s, p_s, labels=list(LABELS), average="macro", zero_division=0)
    return {
        "resamples": n_resamples,
        "macro_f1_95ci": [round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)],
        "accuracy_95ci": [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)],
    }


def risk_coverage_curve(y_true: list[str], probs: np.ndarray, classes: np.ndarray) -> list[dict]:
    pred = classes[probs.argmax(axis=1)]
    conf = probs.max(axis=1)
    truth = np.array(y_true)
    points = []
    for threshold in (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
        mask = conf >= threshold
        accepted = int(mask.sum())
        points.append({
            "threshold": threshold,
            "accepted": accepted,
            "coverage": round(float(mask.mean()), 4),
            "accuracy": round(float(accuracy_score(truth[mask], pred[mask])), 4) if accepted else None,
        })
    return points


def slice_metrics(records: list[dict], probs: np.ndarray, classes: np.ndarray) -> dict:
    truth = np.array([r["labels"][0] for r in records])
    pred = classes[probs.argmax(axis=1)]

    by_language = {}
    for variety in sorted({r["language_variety"] for r in records}):
        mask = np.array([r["language_variety"] == variety for r in records])
        if mask.any():
            by_language[variety] = {
                "count": int(mask.sum()),
                "accuracy": round(float(accuracy_score(truth[mask], pred[mask])), 4),
                "macro_f1": round(float(f1_score(
                    truth[mask], pred[mask], labels=list(LABELS), average="macro", zero_division=0
                )), 4),
            }

    by_phenomenon = {}
    all_tags = sorted({tag for r in records for tag in r.get("phenomena", [])})
    for tag in all_tags:
        mask = np.array([tag in r.get("phenomena", []) for r in records])
        if mask.sum() >= 3:
            by_phenomenon[tag] = {
                "count": int(mask.sum()),
                "accuracy": round(float(accuracy_score(truth[mask], pred[mask])), 4),
            }
    return {"by_language": by_language, "by_phenomenon": by_phenomenon}


def run_benchmark(
    dataset_path: Path = V2_COMBINED_PATH,
    output_path: Path = BENCHMARK_REPORT_PATH,
    n_bootstrap: int = 1000,
) -> dict:
    started = time.monotonic()
    records = read_records(dataset_path)
    splits = {s: [r for r in records if r["split"] == s] for s in ("train", "validation", "test", "challenge")}
    train_x = [r["text"] for r in splits["train"]]
    train_y = [r["labels"][0] for r in splits["train"]]
    val_x = [r["text"] for r in splits["validation"]]
    val_y = [r["labels"][0] for r in splits["validation"]]
    test_x = [r["text"] for r in splits["test"]]
    test_y = [r["labels"][0] for r in splits["test"]]

    models = build_candidate_models()
    results = {}
    val_scores = {}

    for name, model in models.items():
        model.fit(train_x, train_y)
        classes = model.classes_
        val_probs = model.predict_proba(val_x)
        test_probs = model.predict_proba(test_x)
        val_pred = classes[val_probs.argmax(axis=1)]
        test_pred = classes[test_probs.argmax(axis=1)]

        val_f1 = float(f1_score(val_y, val_pred, labels=list(LABELS), average="macro", zero_division=0))
        test_f1 = float(f1_score(test_y, test_pred, labels=list(LABELS), average="macro", zero_division=0))
        test_acc = float(accuracy_score(test_y, test_pred))
        val_scores[name] = round(val_f1, 4)

        class_to_idx = {str(c): i for i, c in enumerate(classes)}
        test_y_idx = np.array([class_to_idx[y] for y in test_y])

        entry = {
            "validation_macro_f1": round(val_f1, 4),
            "validation_accuracy": round(float(accuracy_score(val_y, val_pred)), 4),
            "test_macro_f1": round(test_f1, 4),
            "test_accuracy": round(test_acc, 4),
            "test_ci": bootstrap_ci(test_y, test_pred, n_resamples=n_bootstrap),
            "test_ece": round(expected_calibration_error(test_y_idx, test_probs), 4),
            "test_brier": round(multiclass_brier_score(test_y_idx, test_probs), 4),
            "per_label": {
                lbl: {
                    "precision": round(vals["precision"], 4),
                    "recall": round(vals["recall"], 4),
                    "f1": round(vals["f1-score"], 4),
                    "support": int(vals["support"]),
                }
                for lbl, vals in classification_report(
                    test_y, test_pred, labels=list(LABELS), output_dict=True, zero_division=0
                ).items()
                if lbl in LABELS
            },
            "slices": slice_metrics(splits["test"], test_probs, classes),
            "risk_coverage": risk_coverage_curve(test_y, test_probs, classes),
        }

        if name == "tfidf_logreg":
            val_y_idx = np.array([class_to_idx[y] for y in val_y])
            scaler = TemperatureScaler().fit(model.decision_function(val_x), val_y_idx)
            test_cal_probs = scaler.transform(model.decision_function(test_x))
            entry["temperature_scaling"] = {
                "temperature": round(scaler.temperature, 6),
                "validation": scaler.evaluate(model.decision_function(val_x), val_y_idx),
                "test_ece_after": round(expected_calibration_error(test_y_idx, test_cal_probs), 4),
                "test_brier_after": round(multiclass_brier_score(test_y_idx, test_cal_probs), 4),
                "test_risk_coverage_after": risk_coverage_curve(test_y, test_cal_probs, classes),
            }

        results[name] = entry

    non_dummy = [k for k in models if k != "majority"]
    selected = max(non_dummy, key=lambda k: val_scores[k])

    multi = MultiLabelIntentClassifier(random_state=42).fit(train_x, [[y] for y in train_y])
    multi.tune_threshold(val_x, [[y] for y in val_y])
    challenge_metrics = multi.evaluate(
        [r["text"] for r in splits["challenge"]],
        [r["labels"] for r in splits["challenge"]],
    )

    report = {
        "dataset": dataset_path.name,
        "dataset_sha256": digest(dataset_path),
        "records": len(records),
        "splits": {k: len(v) for k, v in splits.items()},
        "selected_by_validation": selected,
        "validation_macro_f1": val_scores,
        "models": results,
        "multi_label_challenge": challenge_metrics,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "limitations": [
            "All 408 v0.2 records are owner-reviewed by Isaac Emmanuel; independent multi-annotator agreement is still pending.",
            "Lexical models do not capture deep semantic paraphrase as strongly as fine-tuned African-language encoders.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NCID v0.2 multi-model benchmark.")
    parser.add_argument("--dataset", type=Path, default=V2_COMBINED_PATH)
    parser.add_argument("--output", type=Path, default=BENCHMARK_REPORT_PATH)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    report = run_benchmark(args.dataset, args.output, n_bootstrap=args.bootstrap)
    summary = {
        "selected": report["selected_by_validation"],
        "models": {
            k: {
                "val_f1": v["validation_macro_f1"],
                "test_f1": v["test_macro_f1"],
                "test_acc": v["test_accuracy"],
                "ci_95": v["test_ci"]["macro_f1_95ci"],
            }
            for k, v in report["models"].items()
        },
        "multi_label_challenge": report["multi_label_challenge"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
