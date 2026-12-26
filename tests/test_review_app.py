from pathlib import Path

from fastapi.testclient import TestClient

from ncid.review import export_review, export_starter, validate_starter
from ncid.review_app import create_review_app


def test_review_workbench_starter_roundtrip(tmp_path: Path) -> None:
    folder = tmp_path / "starter"
    export_starter(folder)
    client = TestClient(create_review_app(folder))

    meta = client.get("/api/meta")
    assert meta.status_code == 200
    assert meta.json()["mode"] == "starter"
    assert meta.json()["total"] == 24

    items = client.get("/api/items").json()["items"]
    first = items[0]
    save = client.post("/api/items", json={
        "item_id": first["item_id"],
        "reviewer_id": "tester_01",
        "decision": "keep",
        "labels": [],
        "language_variety": "",
        "naturalness": "natural",
        "corrected_text": "",
        "notes": "Looks natural.",
    })
    assert save.status_code == 200
    summary = validate_starter(folder)
    assert summary["decisions"]["keep"] == 1
    assert summary["decisions"]["pending"] == 23


def test_review_workbench_blind_enforces_exclusive_routing(tmp_path: Path) -> None:
    folder = tmp_path / "blind"
    export_review(folder)
    client = TestClient(create_review_app(folder))

    bad = client.post("/api/items", json={
        "item_id": "review-001",
        "reviewer_id": "rev_01",
        "decision": "keep",
        "labels": ["needs_context", "price_enquiry"],
        "language_variety": "pcm",
        "naturalness": "natural",
        "corrected_text": "",
        "notes": "",
    })
    assert bad.status_code == 422

    good = client.post("/api/items", json={
        "item_id": "review-001",
        "reviewer_id": "rev_01",
        "decision": "keep",
        "labels": ["price_enquiry"],
        "language_variety": "pcm",
        "naturalness": "natural",
        "corrected_text": "",
        "notes": "Clear price question.",
    })
    assert good.status_code == 200
