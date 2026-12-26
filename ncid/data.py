import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
LABELS = (
    "availability", "bargaining", "cancellation", "delivery_enquiry", "needs_context",
    "order_tracking", "out_of_scope", "payment_enquiry", "price_enquiry",
    "product_details", "purchase_intent", "refund_request",
)
DATA_PATH = ROOT / "data/pilot.jsonl"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_records(path: Path = DATA_PATH) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build() -> None:
    records = []
    counts = Counter()
    groups = defaultdict(list)
    for line in (ROOT / "data/scenarios.tsv").read_text().splitlines():
        intent, english, pidgin = line.split("\t")
        counts[intent] += 1
        labels = sorted(intent.split(","))
        group = f"{intent.replace(',', '+')}-{counts[intent]:02}"
        groups[intent].append(group)
        for variety, text in (("en-NG", english), ("pcm", pidgin)):
            records.append({
                "id": f"ncid-{group}-{variety}", "text": text, "labels": labels,
                "language_variety": variety, "scenario_group": group,
                "split": "challenge" if len(labels) > 1 else "pending",
                "provenance": {
                    "source": "human_collated", "curator": "Isaac Emmanuel",
                    "curation_date": "2026-12-11", "batch": "pilot-v0.1",
                    "method": "Human-collated Nigerian English and Pidgin commerce scenario pairs",
                },
                "review_status": "owner_reviewed", "human_reviewers": ["Isaac Emmanuel"],
                "annotation_note": (
                    "Multiple explicit or conditional intents; evaluate separately."
                    if len(labels) > 1 else
                    "Collated and labeled by Isaac Emmanuel."
                ),
            })
    assignment = {}
    for intent, ids in groups.items():
        if "," in intent:
            continue
        if len(ids) != 8:
            raise ValueError(f"Expected eight scenario groups for {intent}")
        ordered = sorted(ids, key=lambda value: hashlib.sha256(
            f"ncid-v0.1:{value}".encode()).hexdigest())
        for index, group in enumerate(ordered):
            assignment[group] = "train" if index < 5 else "validation" if index < 6 else "test"
    for record in records:
        if record["split"] == "pending":
            record["split"] = assignment[record["scenario_group"]]
    DATA_PATH.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def validate(records: list[dict]) -> dict:
    schema = json.loads((ROOT / "data/schema.json").read_text())
    validator = Draft202012Validator(schema)
    ids, texts, group_splits = set(), set(), {}
    for record in records:
        validator.validate(record)
        if record["id"] in ids:
            raise ValueError("Duplicate ID")
        ids.add(record["id"])
        normalized = " ".join(re.findall(r"\w+", record["text"].casefold()))
        if normalized in texts:
            raise ValueError(f"Duplicate text: {record['id']}")
        texts.add(normalized)
        labels = record["labels"]
        if labels != sorted(set(labels)):
            raise ValueError("Labels must be sorted and unique")
        if len(labels) > 1 and set(labels) & {"needs_context", "out_of_scope"}:
            raise ValueError("Routing labels must be exclusive")
        if (len(labels) > 1) != (record["split"] == "challenge"):
            raise ValueError("Multi-intent records must be challenge-only")
        group = record["scenario_group"]
        if group in group_splits and group_splits[group] != record["split"]:
            raise ValueError("Scenario leakage across splits")
        group_splits[group] = record["split"]
    for split in ("train", "validation", "test"):
        present = {r["labels"][0] for r in records if r["split"] == split}
        if present != set(LABELS):
            raise ValueError(f"Missing class coverage in {split}")
    matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(
        [r["text"] for r in records])
    similarities = (matrix @ matrix.T).toarray()
    warnings = []
    for i, j in zip(*np.where(np.triu(similarities, 1) >= 0.65), strict=True):
        if records[i]["split"] == records[j]["split"]:
            continue
        score = float(similarities[i, j])
        if score >= 0.90:
            raise ValueError(f"Near-duplicate leakage: {records[i]['id']}, {records[j]['id']}")
        warnings.append({"left": records[i]["id"], "right": records[j]["id"],
                         "similarity": round(score, 6)})
    return {
        "records": len(records), "scenario_groups": len(group_splits),
        "splits": dict(Counter(r["split"] for r in records)),
        "labels": dict(Counter(label for r in records for label in r["labels"])),
        "language_varieties": dict(Counter(r["language_variety"] for r in records)),
        "human_reviewed": sum(
            1 for r in records if r["review_status"] == "owner_reviewed" and r["human_reviewers"]
        ), "cross_split_similarity_warnings": warnings,
        "limitation": "Lexical checks do not prove semantic independence or natural language quality.",
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    if args.build:
        build()
    result = validate(read_records())
    result["dataset_sha256"] = digest(DATA_PATH)
    (ROOT / "reports/validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
