import csv

import pytest

from ncid.review import export_review


def test_blinded_export_omits_proposed_annotations_and_preserves_work(tmp_path):
    output = tmp_path / "review"
    export_review(output)
    with (output / "blind-review.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 216
    assert all(not r["independent_labels"] and not r["reviewer_id"] for r in rows)
    assert "labels" not in rows[0]
    assert all(r["review_id"].startswith("review-") for r in rows)
    assert "price_enquiry" not in (output / "blind-review.csv").read_text()
    with pytest.raises(FileExistsError):
        export_review(output)


def test_starter_is_train_only_and_covers_every_label_and_variety(tmp_path):
    from ncid.data import LABELS, read_records
    from ncid.review import export_starter
    output = tmp_path / "starter"
    export_starter(output)
    with (output / "review.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    train_ids = {r["id"] for r in read_records() if r["split"] == "train"}
    assert len(rows) == 24
    assert {r["id"] for r in rows} <= train_ids
    assert {r["proposed_labels"] for r in rows} == set(LABELS)
    assert {r["proposed_language_variety"] for r in rows} == {"en-NG", "pcm"}
    assert all(not r["corrected_labels"] for r in rows)


def edit_starter(output, updates):
    from ncid.review import STARTER_FIELDS
    with (output / "review.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[0].update(updates)
    with (output / "review.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=STARTER_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_feedback_validation_counts_decisions_without_modifying_data(tmp_path):
    from ncid.data import DATA_PATH, digest
    from ncid.review import export_starter, validate_starter
    output = tmp_path / "starter"
    export_starter(output)
    original_hash = digest(DATA_PATH)
    assert validate_starter(output)["decisions"]["pending"] == 24
    edit_starter(output, {"decision": "change", "corrected_labels": "availability",
                          "naturalness": "natural", "reviewer_id": "test-reviewer",
                          "review_date": "2026-12-11"})
    result = validate_starter(output)
    assert result["decisions"] == {"pending": 23, "keep": 0, "change": 1, "unsure": 0}
    assert not result["source_modified"] and not result["human_review_verified"]
    assert digest(DATA_PATH) == original_hash


@pytest.mark.parametrize("updates", [
    {"decision": "approved"},
    {"reviewer_id": ""},
    {"review_date": "2026-02-30"},
    {"review_date": "20261211"},
    {"corrected_labels": "made_up"},
    {"corrected_labels": "needs_context,availability"},
    {"corrected_labels": "availability,availability"},
    {"corrected_language_variety": "unknown"},
    {"corrected_text": "x" * 501},
    {"text": "Overwritten source message"},
    {"decision": "keep"},
    {"decision": ""},
    {"corrected_labels": "price_enquiry"},
    {"naturalness": ""},
])
def test_feedback_rejects_invalid_or_implicit_decisions(tmp_path, updates):
    from ncid.review import export_starter, validate_starter
    output = tmp_path / "starter"
    export_starter(output)
    edit_starter(output, {"decision": "change", "corrected_labels": "availability",
                          "naturalness": "natural", "reviewer_id": "test-reviewer",
                          "review_date": "2026-12-11", **updates})
    with pytest.raises(ValueError):
        validate_starter(output)


@pytest.mark.parametrize("mutation", ["stale", "held_out", "duplicate", "missing"])
def test_feedback_rejects_wrong_source_or_scope(tmp_path, mutation):
    import json

    from ncid.data import read_records
    from ncid.review import export_starter, validate_starter
    output = tmp_path / "starter"
    export_starter(output)
    if mutation == "stale":
        source = json.loads((output / "source.json").read_text())
        source["dataset_sha256"] = "0" * 64
        (output / "source.json").write_text(json.dumps(source))
    elif mutation == "held_out":
        edit_starter(output, {"id": next(r["id"] for r in read_records() if r["split"] == "test")})
    else:
        path = output / "review.csv"
        lines = path.read_text().splitlines(keepends=True)
        path.write_text("".join(lines + [lines[1]] if mutation == "duplicate" else lines[:-1]))
    with pytest.raises(ValueError):
        validate_starter(output)


@pytest.mark.parametrize("decision", ["keep", "unsure"])
def test_feedback_accepts_explicit_keep_and_unsure(tmp_path, decision):
    from ncid.review import export_starter, validate_starter
    output = tmp_path / "starter"
    export_starter(output)
    edit_starter(output, {"decision": decision, "naturalness": "unsure",
                          "reviewer_notes": "Needs a second fluent reader",
                          "reviewer_id": "test-reviewer", "review_date": "2026-12-11"})
    assert validate_starter(output)["decisions"][decision] == 1
