from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, hamming_loss
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from ncid.data import LABELS

ENCODER_REGISTRY: dict[str, dict[str, str]] = {
    "minilm": {
        "model_id": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "notes": "Pilot v0.1 baseline encoder; fast on CPU.",
    },
    "afroxlmr-base": {
        "model_id": "Davlan/afro-xlmr-base",
        "notes": "AfroXLMR adapted on 17 African languages including Nigerian Pidgin.",
    },
    "afriberta-large": {
        "model_id": "castorini/afriberta_large",
        "notes": "African-language RoBERTa pretrained with Nigerian Pidgin coverage.",
    },
    "multilingual-e5-small": {
        "model_id": "intfloat/multilingual-e5-small",
        "notes": "Compact multilingual sentence embedding model; requires query prefix.",
    },
}


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> float:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for low, high in pairwise(bins):
        if low == 0.0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def multiclass_brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    n_samples, n_classes = probs.shape
    one_hot = np.zeros((n_samples, n_classes), dtype=float)
    one_hot[np.arange(n_samples), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


@dataclass
class TemperatureScaler:
    temperature: float = 1.0

    def fit(self, logits: np.ndarray, y_true: np.ndarray) -> "TemperatureScaler":
        def nll(temp: float) -> float:
            probs = _softmax(logits / temp)
            clipped = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
            return float(-np.mean(np.log(clipped)))

        result = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
        self.temperature = float(result.x)
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return _softmax(logits / self.temperature)

    def evaluate(self, logits: np.ndarray, y_true: np.ndarray) -> dict:
        raw_probs = _softmax(logits)
        cal_probs = self.transform(logits)
        return {
            "temperature": round(self.temperature, 6),
            "before": {
                "ece": round(expected_calibration_error(y_true, raw_probs), 6),
                "brier": round(multiclass_brier_score(y_true, raw_probs), 6),
            },
            "after": {
                "ece": round(expected_calibration_error(y_true, cal_probs), 6),
                "brier": round(multiclass_brier_score(y_true, cal_probs), 6),
            },
        }


class MultiLabelIntentClassifier:
    def __init__(self, threshold: float = 0.5, random_state: int = 42):
        self.threshold = threshold
        self.mlb = MultiLabelBinarizer(classes=list(LABELS))
        self.pipeline = Pipeline([
            ("features", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
            ])),
            ("classifier", OneVsRestClassifier(
                LogisticRegression(class_weight="balanced", max_iter=2000, random_state=random_state)
            )),
        ])

    def fit(self, texts: list[str], label_lists: list[list[str]]) -> "MultiLabelIntentClassifier":
        y_bin = self.mlb.fit_transform(label_lists)
        self.pipeline.fit(texts, y_bin)
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.pipeline.predict_proba(texts)

    def predict_labels(self, texts: list[str], threshold: float | None = None) -> list[list[str]]:
        thresh = self.threshold if threshold is None else threshold
        probs = self.predict_proba(texts)
        results = []
        for row in probs:
            picked = [str(self.mlb.classes_[i]) for i, p in enumerate(row) if p >= thresh]
            if not picked:
                picked = [str(self.mlb.classes_[int(np.argmax(row))])]
            if len(picked) > 1 and {"needs_context", "out_of_scope"}.intersection(picked):
                picked = [str(self.mlb.classes_[int(np.argmax(row))])]
            results.append(sorted(picked))
        return results

    def tune_threshold(self, texts: list[str], label_lists: list[list[str]]) -> float:
        y_true = self.mlb.transform(label_lists)
        probs = self.predict_proba(texts)
        best_t, best_f1 = 0.5, -1.0
        for candidate in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
            pred = (probs >= candidate).astype(int)
            score = float(f1_score(y_true, pred, average="micro", zero_division=0))
            if score > best_f1:
                best_f1 = score
                best_t = candidate
        self.threshold = best_t
        return best_t

    def evaluate(self, texts: list[str], label_lists: list[list[str]]) -> dict:
        y_true = self.mlb.transform(label_lists)
        probs = self.predict_proba(texts)
        y_pred = (probs >= self.threshold).astype(int)
        exact_match = float(np.mean(np.all(y_true == y_pred, axis=1)))
        return {
            "threshold": self.threshold,
            "count": len(texts),
            "micro_f1": round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 6),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
            "exact_match": round(exact_match, 6),
            "hamming_loss": round(float(hamming_loss(y_true, y_pred)), 6),
        }
