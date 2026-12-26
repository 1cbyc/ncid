import pytest

from ncid.data_v2 import (
    V2_COMBINED_PATH,
    V2_DATA_PATH,
    build_combined_v2,
    build_v2_draft,
    validate_v2,
)


def test_v2_expansion_and_combined_build_and_validate(tmp_path) -> None:
    out_exp = tmp_path / "v0_2_exp.jsonl"
    out_comb = tmp_path / "ncid-v0.2.jsonl"
    exp_records = build_v2_draft(output_path=out_exp, reviewed_by_owner=True)
    assert len(exp_records) == 192
    exp_summary = validate_v2(exp_records, check_v1_overlap=True)
    assert exp_summary["human_reviewed"] == 192
    assert exp_summary["review_status"]["owner_reviewed"] == 192

    comb_records = build_combined_v2(v2_expansion_path=out_exp, output_path=out_comb)
    assert len(comb_records) == 408
    comb_summary = validate_v2(comb_records, check_v1_overlap=False)
    assert comb_summary["records"] == 408
    assert comb_summary["splits"] == {"train": 192, "validation": 48, "test": 96, "challenge": 72}
    assert comb_summary["human_reviewed"] == 408


def test_v2_rejects_unreviewed_draft_with_human_reviewer(tmp_path) -> None:
    out = tmp_path / "v0_2_draft.jsonl"
    records = build_v2_draft(output_path=out, reviewed_by_owner=False)
    records[0]["human_reviewers"] = ["Someone"]
    with pytest.raises(ValueError, match="unreviewed_draft cannot list human_reviewers"):
        validate_v2(records)


def test_v2_dataset_files_exist() -> None:
    assert V2_DATA_PATH.exists()
    assert V2_COMBINED_PATH.exists()
