import csv
import json
from pathlib import Path

import pytest

from ncid.iaa import compute_iaa, fleiss_kappa


def _write_blind_csv(path: Path, reviewer: str, rows: list[tuple[str, str]]) -> None:
    fields = ["review_id", "text", "reviewer_id", "review_date", "independent_labels",
              "naturalness", "language_variety", "notes"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for rid, labels in rows:
            writer.writerow({
                "review_id": rid,
                "text": f"sample {rid}",
                "reviewer_id": reviewer,
                "review_date": "2026-12-26",
                "independent_labels": labels,
                "naturalness": "natural",
                "language_variety": "pcm",
                "notes": "",
            })


def test_compute_iaa_agreement_and_disagreements(tmp_path: Path) -> None:
    r1 = tmp_path / "r1.csv"
    r2 = tmp_path / "r2.csv"
    key = tmp_path / "adjudication-key.json"
    _write_blind_csv(r1, "rev_a", [
        ("review-001", "price_enquiry"),
        ("review-002", "bargaining"),
        ("review-003", "cancellation,refund_request"),
        ("review-004", "delivery_enquiry"),
    ])
    _write_blind_csv(r2, "rev_b", [
        ("review-001", "price_enquiry"),
        ("review-002", "price_enquiry"),
        ("review-003", "refund_request,cancellation"),
        ("review-004", "delivery_enquiry"),
    ])
    key.write_text(json.dumps({
        "review-002": {"record_id": "ncid-bargaining-01-pcm", "current_labels": ["bargaining"]},
    }))
    report = compute_iaa([r1, r2], key)
    assert report["shared_items"] == 4
    assert report["unanimous_items"] == 3
    assert report["disagreement_count"] == 1
    assert report["disagreements"][0]["record_id"] == "ncid-bargaining-01-pcm"
    assert report["pairwise"][0]["exact_agreement"] == 0.75
    assert report["fleiss_kappa"] is not None
    assert 0.5 < report["fleiss_kappa"] < 1.0


def test_fleiss_kappa_perfect_agreement() -> None:
    ratings = [["price_enquiry", "price_enquiry", "price_enquiry"],
               ["bargaining", "bargaining", "bargaining"],
               ["availability", "availability", "availability"]]
    assert fleiss_kappa(ratings, ["availability", "bargaining", "price_enquiry"]) == pytest.approx(1.0)


def test_compute_iaa_rejects_exclusive_label_combo(tmp_path: Path) -> None:
    r1 = tmp_path / "r1.csv"
    r2 = tmp_path / "r2.csv"
    _write_blind_csv(r1, "rev_a", [("review-001", "needs_context,price_enquiry")])
    _write_blind_csv(r2, "rev_b", [("review-001", "price_enquiry")])
    with pytest.raises(ValueError, match="Exclusive routing label"):
        compute_iaa([r1, r2])
