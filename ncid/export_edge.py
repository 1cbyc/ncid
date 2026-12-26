import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from ncid.data import DATA_PATH, ROOT, digest, read_records
from ncid.data_v2 import V2_COMBINED_PATH
from ncid.evaluate import lexical_model
from ncid.modeling import MultiLabelIntentClassifier, TemperatureScaler

WORD_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def _extract_word_ngrams(text: str, min_n: int, max_n: int) -> list[str]:
    tokens = WORD_TOKEN_RE.findall(text.lower())
    out = []
    n_tok = len(tokens)
    for n in range(min_n, max_n + 1):
        for i in range(n_tok - n + 1):
            out.append(" ".join(tokens[i : i + n]))
    return out


def _extract_char_wb_ngrams(text: str, min_n: int, max_n: int) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text.lower())
    out = []
    for word in cleaned.split():
        padded = f" {word} "
        length = len(padded)
        for n in range(min_n, max_n + 1):
            if length >= n:
                for i in range(length - n + 1):
                    out.append(padded[i : i + n])
    return out


def _tfidf_vector(ngrams: list[str], vocab: dict[str, int], idf: list[float]) -> dict[int, float]:
    counts = Counter(ngrams)
    vec: dict[int, float] = {}
    norm_sq = 0.0
    for term, count in counts.items():
        idx = vocab.get(term)
        if idx is not None:
            tf = 1.0 + math.log(count)
            val = tf * idf[idx]
            vec[idx] = val
            norm_sq += val * val
    if norm_sq > 0.0:
        inv_norm = 1.0 / math.sqrt(norm_sq)
        for idx in vec:
            vec[idx] *= inv_norm
    return vec


def predict_from_edge_bundle(bundle: dict, text: str) -> dict:
    word_vec = _tfidf_vector(
        _extract_word_ngrams(text, 1, 2),
        bundle["word"]["vocab"],
        bundle["word"]["idf"],
    )
    char_vec = _tfidf_vector(
        _extract_char_wb_ngrams(text, 3, 5),
        bundle["char"]["vocab"],
        bundle["char"]["idf"],
    )
    offset = len(bundle["word"]["idf"])

    classes = bundle["classes"]
    logits = []
    for c_idx in range(len(classes)):
        score = bundle["single_label"]["intercept"][c_idx]
        coef = bundle["single_label"]["coef"][c_idx]
        for idx, val in word_vec.items():
            score += coef[idx] * val
        for idx, val in char_vec.items():
            score += coef[offset + idx] * val
        logits.append(score)

    temp = bundle["calibration"]["temperature"]
    max_logit = max(logits)
    exps = [math.exp(x - max_logit) for x in logits]
    sum_exp = sum(exps)
    raw_probs = [e / sum_exp for e in exps]

    cal_logits = [x / temp for x in logits]
    max_cal = max(cal_logits)
    cal_exps = [math.exp(x - max_cal) for x in cal_logits]
    sum_cal = sum(cal_exps)
    cal_probs = [e / sum_cal for e in cal_exps]

    multi_probs = {}
    for c_idx, label in enumerate(classes):
        m_score = bundle["multi_label"]["intercept"][c_idx]
        m_coef = bundle["multi_label"]["coef"][c_idx]
        for idx, val in word_vec.items():
            m_score += m_coef[idx] * val
        for idx, val in char_vec.items():
            m_score += m_coef[offset + idx] * val
        multi_probs[label] = 1.0 / (1.0 + math.exp(-m_score))

    order = sorted(range(len(classes)), key=lambda i: raw_probs[i], reverse=True)
    return {
        "prediction": classes[order[0]],
        "raw_probabilities": {classes[i]: raw_probs[i] for i in range(len(classes))},
        "calibrated_probabilities": {classes[i]: cal_probs[i] for i in range(len(classes))},
        "multi_label_probabilities": multi_probs,
    }


def export_edge_bundle(output_path: Path, dataset_path: Path = DATA_PATH) -> dict:
    records = read_records(dataset_path)
    is_v2 = dataset_path.name == V2_COMBINED_PATH.name
    model_tag = "tfidf-edge-v0.2" if is_v2 else "tfidf-edge-v0.1"
    train = [r for r in records if r["split"] == "train"]
    val = [r for r in records if r["split"] == "validation"]
    challenge = [r for r in records if r["split"] == "challenge"]

    train_texts = [r["text"] for r in train]
    train_y = [r["labels"][0] for r in train]
    val_texts = [r["text"] for r in val]
    val_y_str = [r["labels"][0] for r in val]

    single = lexical_model().fit(train_texts, train_y)
    classes = [str(c) for c in single.classes_]
    class_to_idx = {c: i for i, c in enumerate(classes)}
    val_y_idx = np.array([class_to_idx[y] for y in val_y_str])

    val_logits = single.decision_function(val_texts)
    scaler = TemperatureScaler().fit(val_logits, val_y_idx)
    calibration_report = scaler.evaluate(val_logits, val_y_idx)

    multi = MultiLabelIntentClassifier(random_state=42).fit(
        train_texts, [[y] for y in train_y]
    )
    multi.tune_threshold(val_texts, [[y] for y in val_y_str])
    multi_challenge_metrics = multi.evaluate(
        [r["text"] for r in challenge],
        [r["labels"] for r in challenge],
    )

    union = single.named_steps["features"]
    word_vec = union.transformer_list[0][1]
    char_vec = union.transformer_list[1][1]
    clf = single.named_steps["classifier"]

    multi_clf = multi.pipeline.named_steps["classifier"]
    multi_coef = [
        [round(float(x), 7) for x in est.coef_[0]]
        for est in multi_clf.estimators_
    ]
    multi_intercept = [round(float(est.intercept_[0]), 7) for est in multi_clf.estimators_]

    bundle = {
        "schema_version": 2,
        "model": model_tag,
        "dataset": dataset_path.name,
        "dataset_sha256": digest(dataset_path),
        "records": len(records),
        "splits": {
            "train": len(train),
            "validation": len(val),
            "test": sum(1 for r in records if r["split"] == "test"),
            "challenge": len(challenge),
        },
        "classes": classes,
        "word": {
            "vocab": {k: int(v) for k, v in sorted(word_vec.vocabulary_.items())},
            "idf": [round(float(x), 7) for x in word_vec.idf_],
        },
        "char": {
            "vocab": {k: int(v) for k, v in sorted(char_vec.vocabulary_.items())},
            "idf": [round(float(x), 7) for x in char_vec.idf_],
        },
        "single_label": {
            "coef": [[round(float(x), 7) for x in row] for row in clf.coef_],
            "intercept": [round(float(x), 7) for x in clf.intercept_],
        },
        "calibration": calibration_report,
        "multi_label": {
            "threshold": multi.threshold,
            "coef": multi_coef,
            "intercept": multi_intercept,
            "challenge_metrics": multi_challenge_metrics,
        },
        "notice": (
            f"NCID {'v0.2' if is_v2 else 'v0.1'} lexical edge model exported from "
            f"{len(records)} owner-reviewed records. Temperature scaling fitted on "
            f"{len(val)} validation messages only; independent multi-annotator review is pending."
        ),
    }

    for sample_text in val_texts[:8]:
        sk_probs = single.predict_proba([sample_text])[0]
        edge_out = predict_from_edge_bundle(bundle, sample_text)
        edge_probs = np.array([edge_out["raw_probabilities"][c] for c in classes])
        max_diff = float(np.max(np.abs(sk_probs - edge_probs)))
        if max_diff > 1e-4:
            raise RuntimeError(f"Edge bundle parity drift {max_diff} on: {sample_text}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(bundle, separators=(",", ":"), ensure_ascii=False) + "\n")
    return {
        "output": str(output_path),
        "bytes": output_path.stat().st_size,
        "word_features": len(bundle["word"]["idf"]),
        "char_features": len(bundle["char"]["idf"]),
        "calibration": calibration_report,
        "multi_label_challenge": multi_challenge_metrics,
    }


def export_onnx(output_path: Path) -> dict:
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import StringTensorType
    except ImportError as exc:
        raise RuntimeError(
            "ONNX export requires optional package 'skl2onnx'. Install it with pip install skl2onnx."
        ) from exc
    records = read_records(DATA_PATH)
    train = [r for r in records if r["split"] == "train"]
    model = lexical_model().fit([r["text"] for r in train], [r["labels"][0] for r in train])
    onnx_model = convert_sklearn(model, initial_types=[("input", StringTensorType([None, 1]))])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(onnx_model.SerializeToString())
    return {"output": str(output_path), "bytes": output_path.stat().st_size}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export NCID lexical model for edge Workers or ONNX.")
    parser.add_argument("--output", type=Path, default=ROOT / "edge-demo/src/model-weights.json")
    parser.add_argument("--dataset", type=Path, default=V2_COMBINED_PATH)
    parser.add_argument("--onnx", type=Path, default=None)
    args = parser.parse_args()
    summary = export_edge_bundle(args.output, dataset_path=args.dataset)
    if args.onnx:
        summary["onnx"] = export_onnx(args.onnx)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
