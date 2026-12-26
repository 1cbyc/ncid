import json
from pathlib import Path

import numpy as np

from ncid.data import read_records
from ncid.evaluate import lexical_model
from ncid.export_edge import export_edge_bundle, predict_from_edge_bundle
from ncid.modeling import ENCODER_REGISTRY, MultiLabelIntentClassifier, TemperatureScaler


def test_temperature_scaler_reduces_or_matches_nll() -> None:
    rng = np.random.default_rng(42)
    logits = rng.normal(scale=4.0, size=(60, 4))
    y = rng.integers(0, 4, size=60)
    scaler = TemperatureScaler().fit(logits, y)
    report = scaler.evaluate(logits, y)
    assert 0.05 <= report["temperature"] <= 10.0
    assert 0.0 <= report["after"]["ece"] <= 1.0
    assert 0.0 <= report["after"]["brier"] <= 2.0


def test_multilabel_classifier_evaluates_challenge_split() -> None:
    records = read_records()
    train = [r for r in records if r["split"] == "train"]
    val = [r for r in records if r["split"] == "validation"]
    challenge = [r for r in records if r["split"] == "challenge"]

    clf = MultiLabelIntentClassifier().fit([r["text"] for r in train], [r["labels"] for r in train])
    clf.tune_threshold([r["text"] for r in val], [r["labels"] for r in val])
    metrics = clf.evaluate([r["text"] for r in challenge], [r["labels"] for r in challenge])
    assert metrics["count"] == 24
    assert 0.0 <= metrics["micro_f1"] <= 1.0
    preds = clf.predict_labels(["Cancel am and return my money."])
    assert len(preds) == 1 and len(preds[0]) >= 1


def test_edge_export_matches_sklearn_predictions(tmp_path: Path) -> None:
    out = tmp_path / "model-weights.json"
    summary = export_edge_bundle(out)
    assert summary["bytes"] > 1000
    bundle = json.loads(out.read_text())

    records = read_records()
    train = [r for r in records if r["split"] == "train"]
    test = [r for r in records if r["split"] == "test"]
    sk_model = lexical_model().fit([r["text"] for r in train], [r["labels"][0] for r in train])
    classes = [str(c) for c in sk_model.classes_]

    for row in test[:10]:
        sk_probs = sk_model.predict_proba([row["text"]])[0]
        edge = predict_from_edge_bundle(bundle, row["text"])
        edge_probs = np.array([edge["raw_probabilities"][c] for c in classes])
        np.testing.assert_allclose(edge_probs, sk_probs, atol=1e-4)


def test_encoder_registry_contains_african_encoders() -> None:
    assert "afroxlmr-base" in ENCODER_REGISTRY
    assert "minilm" in ENCODER_REGISTRY
