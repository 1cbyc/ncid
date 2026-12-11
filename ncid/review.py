import csv
import hashlib
import json
from collections import Counter
from datetime import date
from pathlib import Path

from ncid.data import DATA_PATH, LABELS, ROOT, digest, read_records

STARTER_FIELDS = [
    "id", "text", "proposed_labels", "proposed_language_variety", "decision", "corrected_text",
    "corrected_labels", "corrected_language_variety", "naturalness", "reviewer_notes",
    "reviewer_id", "review_date",
]


def starter_records() -> list[dict]:
    records = [row for row in read_records() if row["split"] == "train"]
    selected_groups = {min(row["scenario_group"] for row in records if row["labels"] == [label])
                       for label in sorted({row["labels"][0] for row in records})}
    return [row for row in records if row["scenario_group"] in selected_groups]


def export_review(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite review work: {output}")
    output.mkdir(parents=True)
    rows = sorted(read_records(), key=lambda r: hashlib.sha256(
        ("ncid-review-v0.1:" + r["id"]).encode()).hexdigest())
    fields = ["review_id", "text", "reviewer_id", "review_date", "independent_labels",
              "naturalness", "language_variety", "notes"]
    with (output / "blind-review.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(rows, start=1):
            writer.writerow({"review_id": f"review-{index:03}", "text": row["text"]})
    (output / "adjudication-key.json").write_text(json.dumps({
        f"review-{index:03}": {"record_id": row["id"], "proposed_labels": row["labels"]}
        for index, row in enumerate(rows, start=1)
    }, indent=2) + "\n")
    (output / "source.json").write_text(json.dumps({
        "dataset_sha256": digest(DATA_PATH), "records": len(rows),
        "instructions": "Share only blind-review.csv and the annotation guide with reviewers. Keep the adjudication key hidden until independent review is finished. Complete independently using docs/ANNOTATION.md. Do not consult proposed "
                        "labels or model predictions before annotation. This export does not "
                        "mark any source record reviewed. Keep reviewer details private unless "
                        "the reviewer agrees to publication.",
    }, indent=2) + "\n")


def export_starter(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite review work: {output}")
    output.mkdir(parents=True)
    selected = starter_records()
    with (output / "review.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=STARTER_FIELDS)
        writer.writeheader()
        for row in selected:
            writer.writerow({"id": row["id"], "text": row["text"],
                             "proposed_labels": ",".join(row["labels"]),
                             "proposed_language_variety": row["language_variety"]})
    (output / "source.json").write_text(json.dumps({
        "dataset_sha256": digest(DATA_PATH), "records": len(selected), "source_split": "train",
        "review_status": "not_started", "blind": False,
        "instructions": "Proposed labels are visible for owner feedback, not blind agreement "
                        "measurement. Edit review.csv; source data is unchanged. Incorporate "
                        "feedback only into a new version. Do not modify v0.1 test data or reports.",
    }, indent=2) + "\n")


def validate_starter(folder: Path) -> dict:
    source = json.loads((folder / "source.json").read_text())
    expected = {row["id"]: row for row in starter_records()}
    if (source.get("dataset_sha256") != digest(DATA_PATH)
            or source.get("source_split") != "train" or source.get("blind") is not False
            or source.get("records") != len(expected)):
        raise ValueError("Worksheet source does not match the current training starter")
    with (folder / "review.csv").open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != STARTER_FIELDS:
            raise ValueError("Worksheet columns differ from the current starter format")
        rows = list(reader)
    seen = set()
    decisions = Counter()
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise ValueError("Malformed worksheet row")
        record_id = row["id"]
        if record_id not in expected or record_id in seen:
            raise ValueError("Unknown, held-out, or duplicate record in starter worksheet")
        seen.add(record_id)
        original = expected[record_id]
        if (row["text"] != original["text"]
                or row["proposed_labels"] != ",".join(original["labels"])
                or row["proposed_language_variety"] != original["language_variety"]):
            raise ValueError(f"Original proposal was edited: {record_id}")
        feedback = {key: row[key].strip() for key in STARTER_FIELDS[4:]}
        decision = feedback["decision"]
        if not decision:
            decisions["pending"] += 1
            if any(feedback.values()):
                raise ValueError(f"Feedback requires an explicit decision: {record_id}")
            continue
        if decision not in {"keep", "change", "unsure"}:
            raise ValueError(f"Unknown review decision: {record_id}")
        if not feedback["reviewer_id"]:
            raise ValueError(f"Reviewer alias is missing: {record_id}")
        try:
            parsed_date = date.fromisoformat(feedback["review_date"])
            if parsed_date.isoformat() != feedback["review_date"]:
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"Review date must be YYYY-MM-DD: {record_id}") from exc
        if feedback["naturalness"] not in {"natural", "needs_edit", "unsure"}:
            raise ValueError(f"Naturalness must be natural, needs_edit, or unsure: {record_id}")
        corrections = [feedback[key] for key in
                       ("corrected_text", "corrected_labels", "corrected_language_variety")]
        if decision != "change" and any(corrections):
            raise ValueError(f"Corrections require a change decision: {record_id}")
        if decision == "unsure" and not feedback["reviewer_notes"]:
            raise ValueError(f"An unsure decision needs a note: {record_id}")
        text, labels, variety = corrections
        if len(text) > 500:
            raise ValueError(f"Corrected text exceeds 500 characters: {record_id}")
        parsed_labels = [label.strip() for label in labels.split(",")] if labels else []
        if parsed_labels and (not set(parsed_labels) <= set(LABELS)
                              or len(set(parsed_labels)) != len(parsed_labels)
                              or (len(parsed_labels) > 1 and
                                  {"needs_context", "out_of_scope"}.intersection(parsed_labels))):
            raise ValueError(f"Invalid corrected labels: {record_id}")
        if variety and variety not in {"en-NG", "pcm"}:
            raise ValueError(f"Invalid corrected language variety: {record_id}")
        if decision == "change" and not (
            (text and text != original["text"])
            or (parsed_labels and set(parsed_labels) != set(original["labels"]))
            or (variety and variety != original["language_variety"])
        ):
            raise ValueError(f"Change decision has no changed proposal: {record_id}")
        decisions[decision] += 1
    if seen != set(expected):
        raise ValueError("Starter rows are missing; leave unreviewed rows blank instead")
    return {"dataset_sha256": source["dataset_sha256"], "worksheet_sha256": digest(folder / "review.csv"),
            "records": len(rows), "decisions": {key: decisions[key] for key in
                                               ("pending", "keep", "change", "unsure")},
            "source_modified": False, "human_review_verified": False,
            "notice": "Checks worksheet structure only. Decisions require human verification and "
                      "adjudication before use in a new dataset version."}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--starter", action="store_true")
    parser.add_argument("--validate-starter", type=Path, metavar="FOLDER")
    args = parser.parse_args()
    if args.validate_starter:
        if args.starter or args.output:
            parser.error("--validate-starter cannot be combined with export options")
        print(json.dumps(validate_starter(args.validate_starter), indent=2))
        raise SystemExit(0)
    output = args.output or ROOT / "review-work" / (
        "starter-v0.1" if args.starter else "pilot-v0.1-blind")
    (export_starter if args.starter else export_review)(output)
    print(f"Prepared review worksheet: {output}")
