import copy
import json

import pytest
from jsonschema import ValidationError

from ncid.data import DATA_PATH, ROOT, read_records, validate


def test_committed_corpus_passes_and_preserves_pairs():
    result = validate(read_records())
    assert result["records"] == 216
    assert result["splits"] == {"train": 120, "validation": 24, "test": 48, "challenge": 24}
    assert result["human_reviewed"] == 0


@pytest.mark.parametrize("mutation", ["group_leak", "duplicate", "fake_review", "exclusive", "blank"])
def test_rejects_invalid_corpus(mutation):
    records = copy.deepcopy(read_records())
    if mutation == "group_leak":
        records[0]["split"] = "test" if records[0]["split"] == "train" else "train"
    elif mutation == "duplicate":
        records[1]["text"] = records[0]["text"].upper() + "!!!"
    elif mutation == "fake_review":
        records[0]["review_status"] = "human_reviewed"
    elif mutation == "exclusive":
        records[0]["labels"] = ["availability", "needs_context"]
        records[0]["split"] = "challenge"
    else:
        records[0]["text"] = "   "
    with pytest.raises((ValueError, ValidationError)):
        validate(records)


def test_schema_disallows_unexpected_fields():
    records = read_records()
    records[0]["private_customer_id"] = "123"
    with pytest.raises(ValidationError):
        validate(records)


def test_split_assignment_is_deterministic(tmp_path, monkeypatch):
    from ncid import data
    target = tmp_path / "pilot.jsonl"
    monkeypatch.setattr(data, "DATA_PATH", target)
    data.build()
    assert target.read_bytes() == DATA_PATH.read_bytes()


def test_splits_have_no_exact_cross_group_text_duplicates():
    rows = read_records()
    assert len({r["text"].casefold() for r in rows}) == len(rows)
    assert all(r["provenance"]["source"] == "original_synthetic" for r in rows)
    assert json.loads((ROOT / "data/schema.json").read_text())["additionalProperties"] is False
