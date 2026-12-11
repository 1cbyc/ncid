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
    assert all(row["review_status"] == "unreviewed" for row in rows)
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
