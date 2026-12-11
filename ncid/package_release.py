import json
import shutil
from pathlib import Path

from ncid.data import DATA_PATH, ROOT, digest, read_records, validate
from ncid.publication_check import (
    PUBLIC_DATA,
    PUBLIC_DOCUMENTS,
    PUBLIC_REPORTS,
    check_markdown,
    check_paths,
)


def package(target: Path) -> dict:
    records = read_records()
    validate(records)
    report = json.loads((ROOT / "reports/evaluation.json").read_text())
    if report["dataset_sha256"] != digest(DATA_PATH):
        raise ValueError("Evaluation report is stale for this dataset")
    import joblib
    bundle = joblib.load(ROOT / "artifacts/demo.joblib")
    if bundle["selection"] != report["selection"]:
        raise ValueError("Demo artifact differs from the evaluated selection")
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite release folder: {target}")
    dataset = target / "dataset"
    space = target / "space"
    dataset.mkdir(parents=True)
    space.mkdir()
    for split in ("train", "validation", "test", "challenge"):
        rows = [row for row in records if row["split"] == split]
        (dataset / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    shutil.copy2(ROOT / "docs/DATASET-CARD.md", dataset / "README.md")
    shutil.copy2(ROOT / "data/schema.json", dataset / "schema.json")
    shutil.copy2(ROOT / "data/scenarios.tsv", dataset / "scenarios.tsv")
    for name in PUBLIC_DOCUMENTS:
        source = ROOT / "docs" / name
        check_markdown(source.read_text(), name)
        destination = dataset / "docs" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    (dataset / "reports").mkdir()
    for name in PUBLIC_REPORTS:
        shutil.copy2(ROOT / "reports" / name, dataset / "reports" / name)
    for folder in ("ncid", "web"):
        shutil.copytree(ROOT / folder, space / folder,
                        ignore=shutil.ignore_patterns("__pycache__", "ci", "baseline-only"))
    for folder, names in (("data", PUBLIC_DATA), ("reports", PUBLIC_REPORTS)):
        (space / folder).mkdir()
        for name in names:
            shutil.copy2(ROOT / folder / name, space / folder / name)
    (space / "artifacts").mkdir()
    shutil.copy2(ROOT / "artifacts/demo.joblib", space / "artifacts/demo.joblib")
    (space / "release").mkdir()
    shutil.copy2(ROOT / "release/requirements.txt", space / "release/requirements.txt")
    shutil.copy2(ROOT / "Dockerfile", space / "Dockerfile")
    shutil.copy2(ROOT / ".dockerignore", space / ".dockerignore")
    shutil.copy2(ROOT / "release/SPACE-README.md", space / "README.md")
    shutil.copy2(ROOT / "uv.lock", space / "uv.lock")
    shutil.copy2(ROOT / "pyproject.toml", space / "pyproject.toml")
    for name in ("LICENSE", "NOTICE"):
        source = ROOT / name
        if source.exists():
            shutil.copy2(source, space / name)
    if (ROOT / "LICENSE").exists():
        shutil.copy2(ROOT / "LICENSE", dataset / "CODE-LICENSE")
    if (ROOT / "NOTICE").exists():
        shutil.copy2(ROOT / "NOTICE", dataset / "NOTICE")
    data_license = ROOT / "data/LICENSE"
    if data_license.exists():
        shutil.copy2(data_license, dataset / "LICENSE")
    check_paths([str(path.relative_to(target)) for path in target.rglob("*")])
    manifest = {
        "dataset_sha256": digest(DATA_PATH),
        "review_status": "unreviewed", "human_reviewed_records": 0,
        "publication_status": "prepared_not_published",
        "files": {str(path.relative_to(target)): digest(path)
                  for path in sorted(target.rglob("*")) if path.is_file()},
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"path": str(target), "files": len(manifest["files"]),
            "dataset_sha256": manifest["dataset_sha256"]}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "release/build/v0.1")
    args = parser.parse_args()
    print(json.dumps(package(args.output), indent=2))
