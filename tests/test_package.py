import json

import pytest

from ncid.data import ROOT
from ncid.package_release import package


def test_package_matches_evaluated_artifact_and_keeps_provenance(tmp_path):
    if not (ROOT / "artifacts/demo.joblib").exists():
        pytest.skip("Generate evaluated local model artifacts before packaging")
    target = tmp_path / "release"
    summary = package(target)
    assert summary["files"] > 15
    rows = [json.loads(line) for line in (target / "dataset/train.jsonl").read_text().splitlines()]
    assert len(rows) == 120
    assert all(row["review_status"] == "owner_reviewed" for row in rows)
    assert (target / "space/artifacts/demo.joblib").exists()
    assert not list(target.rglob("*.pyc"))
    assert not list(target.rglob(".env"))
    assert not list(target.rglob("operations"))
    assert not list(target.rglob("review-work"))
    assert not list(target.rglob("AGENTS.md"))
    assert not list(target.rglob("ROADMAP.md"))
    manifest = json.loads((target / "manifest.json").read_text())
    assert manifest["publication_status"] == "prepared_not_published"
    with pytest.raises(FileExistsError):
        package(target)


@pytest.mark.parametrize("mutation", ["changed", "extra", "missing", "symlink", "traversal"])
def test_verifier_rejects_modified_or_unsafe_bundles(tmp_path, mutation):
    from ncid.verify_release import verify
    if not (ROOT / "artifacts/demo.joblib").exists():
        pytest.skip("Generate evaluated local model artifacts before packaging")
    target = tmp_path / "release"
    package(target)
    if mutation == "changed":
        (target / "dataset/train.jsonl").write_text("changed")
    elif mutation == "extra":
        (target / "space/private-notes.txt").write_text("must not ship")
    elif mutation == "missing":
        (target / "dataset/test.jsonl").unlink()
    elif mutation == "symlink":
        (target / "link").symlink_to(ROOT / "AGENTS.md")
    else:
        manifest = json.loads((target / "manifest.json").read_text())
        manifest["files"]["../outside"] = "0" * 64
        (target / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        verify(target)


def test_dataset_bundle_can_prepare_and_validate_its_own_review(tmp_path):
    import os
    import subprocess
    import sys

    if not (ROOT / "artifacts/demo.joblib").exists():
        pytest.skip("Generate evaluated local model artifacts before packaging")
    target = tmp_path / "release"
    package(target)
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    output = tmp_path / "private-review"
    subprocess.run([sys.executable, "-m", "ncid.review", "--starter", "--output", str(output)],
                   cwd=target / "dataset", env=env, check=True, capture_output=True, text=True)
    result = subprocess.run(
        [sys.executable, "-m", "ncid.review", "--validate-starter", str(output)],
        cwd=target / "dataset", env=env, check=True, capture_output=True, text=True)
    report = json.loads(result.stdout)
    assert report["records"] == 24
    assert report["decisions"] == {"pending": 24, "keep": 0, "change": 0, "unsure": 0}
    assert not report["human_review_verified"]
