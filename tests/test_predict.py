import copy

import numpy as np
import pytest

from ncid.data import DATA_PATH, digest
from ncid.predict import Predictor


class FixedModel:
    classes_ = np.array(["price_enquiry", "bargaining", "needs_context"])

    def predict_proba(self, text):
        return np.array([[0.45, 0.4, 0.15]])


def make_bundle():
    return {"model": FixedModel(), "selection": {
        "selected": "tfidf", "dataset_sha256": digest(DATA_PATH),
        "abstention": {"threshold": 0.6}}}


def test_predictor_abstains_and_ranks_without_claiming_calibration():
    result = Predictor(make_bundle()).predict("How much?")
    assert result["status"] == "uncertain"
    assert result["prediction"] == "price_enquiry"
    assert [r["score"] for r in result["alternatives"]] == [0.45, 0.4, 0.15]
    assert "not calibrated" in result["notice"]


def test_predictor_rejects_stale_artifact():
    bundle = copy.deepcopy(make_bundle())
    bundle["selection"]["dataset_sha256"] = "outdated"
    with pytest.raises(ValueError, match="does not match"):
        Predictor(bundle)


@pytest.mark.parametrize("text", ["", " ", "x" * 501, None, 42])
def test_predictor_boundary_validation(text):
    with pytest.raises(ValueError):
        Predictor(make_bundle()).predict(text)
