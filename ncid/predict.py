import numpy as np

from ncid.data import DATA_PATH, ROOT, digest


class Predictor:
    def __init__(self, bundle: dict):
        self.model = bundle["model"]
        self.selection = bundle["selection"]
        if self.selection["dataset_sha256"] != digest(DATA_PATH):
            raise ValueError("Model artifact does not match current dataset")
        self.encoder = None
        if self.selection["selected"] == "minilm":
            import torch
            from sentence_transformers import SentenceTransformer
            torch.set_num_threads(2)
            pin = self.selection["encoder"]
            self.encoder = SentenceTransformer(pin["model_id"], revision=pin["revision"],
                                               device="cpu", trust_remote_code=False)

    @classmethod
    def load(cls):
        import joblib
        return cls(joblib.load(ROOT / "artifacts/demo.joblib"))

    def predict(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip() or len(text) > 500:
            raise ValueError("Enter a message between 1 and 500 characters.")
        features = self.encoder.encode([text], normalize_embeddings=True,
                                       show_progress_bar=False) if self.encoder else [text]
        probabilities = self.model.predict_proba(features)[0]
        order = np.argsort(probabilities)[::-1][:3]
        choices = [{"label": str(self.model.classes_[i]), "score": float(probabilities[i])}
                   for i in order]
        threshold = self.selection["abstention"]["threshold"]
        qualified = self.selection["abstention"].get("qualified", False)
        uncertain = not qualified or choices[0]["score"] < threshold
        return {"status": "uncertain" if uncertain else "tentative",
                "prediction": choices[0]["label"], "alternatives": choices,
                "threshold": threshold, "threshold_qualified": qualified, "model": self.selection["selected"],
                "notice": "Synthetic, human-unreviewed pilot. Scores are not calibrated confidence. "
                          "Multiple intents and unfamiliar messages may be misclassified."}
