import json
import os
import shutil
import signal
import sys
from pathlib import Path

from ncid.data import ROOT, digest
from ncid.experiment import load_inputs, run, write_json


def verify_cache(manifest_path: Path, cache: Path) -> None:
    expected = json.loads(manifest_path.read_text())
    actual = {str(p.relative_to(cache)) for p in cache.rglob("*") if p.is_file()}
    if not expected or actual != set(expected):
        raise ValueError("Encoder cache file inventory differs from manifest")
    for name, sha in expected.items():
        path = cache / name
        if (not path.resolve().is_relative_to(cache.resolve()) or path.is_symlink()
                or digest(path) != sha):
            raise ValueError("Encoder cache integrity check failed")


def export_artifacts(source: Path, model_dir: Path, data_dir: Path, complete: bool) -> None:
    report_names = ("run-config.json", "report.json", "model.json", "files.json")
    for name in report_names:
        path = source / name
        if path.is_file():
            shutil.copy2(path, data_dir / name)
    if (source / "step-5.pt").is_file():
        shutil.copy2(source / "step-5.pt", data_dir / "step-5.pt")
    if complete:
        if (source / "encoder").exists():
            shutil.copytree(source / "encoder", model_dir / "encoder")
        for name in ("head.pt", "model.json", "majority.joblib", "tfidf.joblib",
                     "frozen-head.joblib"):
            if (source / name).is_file():
                shutil.copy2(source / name, model_dir / name)
    write_json(data_dir / "export.json", {
        "status": "complete" if complete else "incomplete",
        "purpose": "pilot_pipeline_smoke",
        "model_files": {str(p.relative_to(model_dir)): digest(p)
                        for p in sorted(model_dir.rglob("*")) if p.is_file()},
        "report_files": {str(p.relative_to(data_dir)): digest(p)
                         for p in sorted(data_dir.rglob("*")) if p.is_file()},
    })


def execute(inputs: Path, output: Path, model_dir: Path, data_dir: Path,
            mode: str, device: str) -> dict:
    if model_dir.resolve() == data_dir.resolve():
        raise ValueError("Model and report destinations must differ")
    for folder in (model_dir, data_dir):
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise FileExistsError("Refusing to overwrite existing SageMaker outputs")
    load_inputs(inputs)
    complete = False
    try:
        result = run(inputs, output, mode, device, 42)
        complete = True
        return result
    except Exception as error:
        (data_dir / "failure").write_text(f"{type(error).__name__}: {error}\n")
        raise
    finally:
        export_artifacts(output, model_dir, data_dir, complete)


def main() -> None:
    if sys.argv[1:] not in ([], ["train"]):
        raise ValueError("Only the SageMaker train command is supported")
    mode = os.environ.get("NCID_MODE", "encoder-smoke")
    device = os.environ.get("NCID_DEVICE", "cuda")
    if mode == "encoder-smoke":
        verify_cache(ROOT / "model-cache.json", ROOT / "model-cache")

    def interrupted(signum, frame):
        raise InterruptedError("SageMaker requested training termination")

    def expired(signum, frame):
        raise TimeoutError("Training process exceeded its one-hour deadline")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(3600)
    try:
        execute(ROOT / "inputs", ROOT / "artifacts/experiments/sagemaker-smoke",
                Path("/opt/ml/model"), Path("/opt/ml/output/data"), mode, device)
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
