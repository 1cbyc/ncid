import numpy as np

from ncid.data import LABELS
from ncid.evaluate import choose_threshold, lexical_model, summarize


def test_unseen_tokens_do_not_enter_training_vocabulary():
    model = lexical_model().fit(["price of rice", "where is parcel"], ["price_enquiry", "order_tracking"])
    model.predict_proba(["qzxunseenmarker"])
    word = dict(model.named_steps["features"].transformer_list)["word"]
    assert "qzxunseenmarker" not in word.vocabulary_


def test_abstention_fallback_and_qualified_threshold():
    classes = np.array(["a", "b"])
    poor = choose_threshold(["b"] * 8, np.array([[0.9, 0.1]] * 8), classes)
    assert not poor["qualified"] and poor["threshold"] == 0.6
    good = choose_threshold(["a"] * 8, np.array([[0.9, 0.1]] * 8), classes)
    assert good["qualified"] and good["threshold"] == 0.2


def test_summary_no_accepted_predictions_has_null_accuracy():
    rows = [{"id": str(i), "text": "example", "labels": [LABELS[i]],
             "language_variety": variety}
            for i, variety in enumerate(("en-NG", "pcm"))]
    result = summarize(rows, np.full((2, len(LABELS)), 1 / len(LABELS)), np.array(LABELS), 0.6)
    assert result["selective"]["accepted"] == 0
    assert result["selective"]["accuracy"] is None
    assert len(result["confusion_matrix"]) == 12
