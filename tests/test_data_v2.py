import pytest

from ncid.data_v2 import V2_DATA_PATH, build_v2_draft, validate_v2


def test_v2_draft_builds_and_validates_cleanly(tmp_path) -> None:
    out = tmp_path / "v0_2_draft.jsonl"
    records = build_v2_draft(output_path=out)
    assert len(records) == 192
    summary = validate_v2(records)
    assert summary["records"] == 192
    assert summary["human_reviewed"] == 0
    assert summary["review_status"]["unreviewed_draft"] == 192
    assert summary["splits"]["challenge"] == 48
    assert summary["splits"]["train"] + summary["splits"]["validation"] + summary["splits"]["test"] == 144


def test_v2_rejects_unreviewed_draft_with_human_reviewer(tmp_path) -> None:
    out = tmp_path / "v0_2_draft.jsonl"
    records = build_v2_draft(output_path=out)
    records[0]["human_reviewers"] = ["Someone"]
    with pytest.raises(ValueError, match="unreviewed_draft cannot list human_reviewers"):
        validate_v2(records)


def test_v2_dataset_file_exists_after_build() -> None:
    assert V2_DATA_PATH.exists()
