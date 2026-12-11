import json

import pytest

from ncid import experiment, sagemaker_entrypoint
from ncid.data import digest


def test_cache_verification_rejects_tampering_and_extra_files(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    weights = cache / "model.safetensors"
    weights.write_bytes(b"weights")
    manifest = tmp_path / "cache.json"
    manifest.write_text(json.dumps({weights.name: digest(weights)}))
    sagemaker_entrypoint.verify_cache(manifest, cache)
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        sagemaker_entrypoint.verify_cache(manifest, cache)
    weights.write_bytes(b"weights")
    (cache / "extra").write_text("not approved")
    with pytest.raises(ValueError, match="inventory"):
        sagemaker_entrypoint.verify_cache(manifest, cache)


def test_sagemaker_layout_exports_without_historical_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "EXPERIMENT_ROOT", tmp_path)
    inputs = tmp_path / "inputs"
    experiment.prepare(inputs)
    model = tmp_path / "model"
    reports = tmp_path / "reports"
    sagemaker_entrypoint.execute(inputs, tmp_path / "run", model, reports, "lexical", "cpu")
    exported = json.loads((reports / "export.json").read_text())
    assert exported["status"] == "complete"
    assert set(exported["model_files"]) == {"majority.joblib", "tfidf.joblib"}
    assert (reports / "report.json").is_file()
    assert not (reports / "failure").exists()
    with pytest.raises(FileExistsError):
        sagemaker_entrypoint.execute(inputs, tmp_path / "run2", model, reports, "lexical", "cpu")


def test_interruption_exports_checkpoint_without_claiming_completion(tmp_path, monkeypatch):
    monkeypatch.setattr(sagemaker_entrypoint, "load_inputs", lambda _: None)

    def interrupted(inputs, output, mode, device, seed):
        output.mkdir()
        (output / "step-5.pt").write_bytes(b"checkpoint")
        raise InterruptedError("termination")

    monkeypatch.setattr(sagemaker_entrypoint, "run", interrupted)
    with pytest.raises(InterruptedError):
        sagemaker_entrypoint.execute(tmp_path, tmp_path / "run", tmp_path / "model",
                                     tmp_path / "reports", "encoder-smoke", "cuda")
    exported = json.loads((tmp_path / "reports/export.json").read_text())
    assert exported["status"] == "incomplete"
    assert exported["model_files"] == {}
    assert (tmp_path / "reports/step-5.pt").read_bytes() == b"checkpoint"
    assert "InterruptedError" in (tmp_path / "reports/failure").read_text()
