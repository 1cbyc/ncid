import csv
import hashlib
import json
from pathlib import Path

from ncid.data import DATA_PATH, ROOT, digest, read_records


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
    records = [row for row in read_records() if row["split"] == "train"]
    selected_groups = {min(row["scenario_group"] for row in records if row["labels"] == [label])
                       for label in sorted({row["labels"][0] for row in records})}
    selected = [row for row in records if row["scenario_group"] in selected_groups]
    fields = ["id", "text", "proposed_labels", "proposed_language_variety", "corrected_text",
              "corrected_labels", "naturalness", "reviewer_notes", "reviewer_id", "review_date"]
    with (output / "review.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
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


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--starter", action="store_true")
    args = parser.parse_args()
    output = args.output or ROOT / "review-work" / (
        "starter-v0.1" if args.starter else "pilot-v0.1-blind")
    (export_starter if args.starter else export_review)(output)
    print(f"Prepared review worksheet: {output}")
