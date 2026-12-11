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
