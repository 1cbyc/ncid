import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator
from sklearn.feature_extraction.text import TfidfVectorizer

from ncid.data import DATA_PATH as V1_DATA_PATH
from ncid.data import LABELS, ROOT, digest, read_records

V2_SCENARIOS_PATH = ROOT / "data/v0_2_draft_scenarios.tsv"
V2_DATA_PATH = ROOT / "data/v0_2_draft.jsonl"
V2_COMBINED_PATH = ROOT / "data/ncid-v0.2.jsonl"
V2_SCHEMA_PATH = ROOT / "data/schema-v0.2.json"
V2_VALIDATION_PATH = ROOT / "reports/v0.2-draft-validation.json"
V2_COMBINED_VALIDATION_PATH = ROOT / "reports/v0.2-validation.json"


def build_v2_draft(
    scenarios_path: Path = V2_SCENARIOS_PATH,
    output_path: Path = V2_DATA_PATH,
    reviewed_by_owner: bool = True,
) -> list[dict]:
    records = []
    counts: Counter[str] = Counter()
    groups: defaultdict[str, list[str]] = defaultdict(list)

    for line_no, raw in enumerate(scenarios_path.read_text().splitlines(), start=1):
        if not raw.strip() or raw.startswith("#"):
            continue
        parts = raw.split("\t")
        if len(parts) != 5:
            raise ValueError(f"Expected 5 TSV columns on line {line_no}: got {len(parts)}")
        intent, phenomena_raw, english, pidgin, variety_second = parts
        counts[intent] += 1
        labels = sorted(x.strip() for x in intent.split(",") if x.strip())
        phenomena = sorted(x.strip() for x in phenomena_raw.split(",") if x.strip())
        if len(labels) > 1 and "multi_intent" not in phenomena:
            phenomena = sorted([*phenomena, "multi_intent"])
        group = f"v02-{intent.replace(',', '+')}-{counts[intent]:02}"
        groups[intent].append(group)

        variants = [("en-NG", english.strip()), (variety_second.strip(), pidgin.strip())]
        for idx, (variety, text) in enumerate(variants, start=1):
            suffix = variety if idx == 1 else f"{variety}-b"
            records.append({
                "id": f"ncid-{group}-{suffix}",
                "text": text,
                "labels": labels,
                "language_variety": variety,
                "scenario_group": group,
                "split": "challenge" if len(labels) > 1 else "pending",
                "phenomena": phenomena,
                "provenance": {
                    "source": "human_collated" if reviewed_by_owner else "ai_draft_unreviewed",
                    "curator": "Isaac Emmanuel" if reviewed_by_owner else "Isaac Emmanuel (pending review)",
                    "curation_date": "2026-12-26",
                    "batch": "v0.2-expansion-001",
                    "method": (
                        "Nigerian English, Pidgin, and code-switched scenario pairs reviewed and approved by Isaac Emmanuel."
                        if reviewed_by_owner else
                        "Unreviewed draft scenario pairs covering shorthand, code-switching, negation, and hard class boundaries."
                    ),
                },
                "review_status": "owner_reviewed" if reviewed_by_owner else "unreviewed_draft",
                "human_reviewers": ["Isaac Emmanuel"] if reviewed_by_owner else [],
                "annotation_note": (
                    "Owner-reviewed multi-intent record; independent multi-annotator review pending."
                    if reviewed_by_owner and len(labels) > 1 else
                    "Owner-reviewed v0.2 record; independent multi-annotator review pending."
                    if reviewed_by_owner else
                    "Unreviewed draft candidate; requires human review before promotion to v0.2."
                ),
            })

    assignment: dict[str, str] = {}
    for intent, ids in groups.items():
        if "," in intent:
            continue
        if len(ids) < 6:
            raise ValueError(f"Expected at least 6 scenario groups for {intent}, got {len(ids)}")
        ordered = sorted(
            ids,
            key=lambda value: hashlib.sha256(f"ncid-v0.2-draft:{value}".encode()).hexdigest(),
        )
        n = len(ordered)
        n_train = max(3, round(n * 0.5))
        n_val = max(1, (n - n_train) // 2)
        for index, group in enumerate(ordered):
            if index < n_train:
                assignment[group] = "train"
            elif index < n_train + n_val:
                assignment[group] = "validation"
            else:
                assignment[group] = "test"

    for record in records:
        if record["split"] == "pending":
            record["split"] = assignment[record["scenario_group"]]

    output_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    return records


def build_combined_v2(
    v1_path: Path = V1_DATA_PATH,
    v2_expansion_path: Path = V2_DATA_PATH,
    output_path: Path = V2_COMBINED_PATH,
) -> list[dict]:
    v1_rows = read_records(v1_path)
    v2_rows = read_records(v2_expansion_path)
    combined = []
    for row in v1_rows:
        migrated = dict(row)
        migrated["id"] = f"ncid-v02-v01-{row['id'].removeprefix('ncid-')}"
        migrated["phenomena"] = ["multi_intent"] if len(row["labels"]) > 1 else []
        combined.append(migrated)
    combined.extend(v2_rows)
    output_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in combined))
    return combined


def validate_v2(
    records: list[dict],
    v1_records: list[dict] | None = None,
    schema_path: Path = V2_SCHEMA_PATH,
    check_v1_overlap: bool = True,
) -> dict:
    schema = json.loads(schema_path.read_text())
    validator = Draft202012Validator(schema)
    ids: set[str] = set()
    texts: set[str] = set()
    group_splits: dict[str, str] = {}

    for record in records:
        validator.validate(record)
        if record["id"] in ids:
            raise ValueError(f"Duplicate ID: {record['id']}")
        ids.add(record["id"])
        normalized = " ".join(re.findall(r"\w+", record["text"].casefold()))
        if normalized in texts:
            raise ValueError(f"Duplicate normalized text: {record['id']}")
        texts.add(normalized)
        labels = record["labels"]
        if labels != sorted(set(labels)):
            raise ValueError(f"Labels must be sorted and unique: {record['id']}")
        if len(labels) > 1 and set(labels) & {"needs_context", "out_of_scope"}:
            raise ValueError(f"Exclusive routing label combined: {record['id']}")
        if (len(labels) > 1) != (record["split"] == "challenge"):
            raise ValueError(f"Multi-intent records must be challenge-only: {record['id']}")
        if record["review_status"] == "unreviewed_draft" and record["human_reviewers"]:
            raise ValueError(f"unreviewed_draft cannot list human_reviewers: {record['id']}")
        if record["review_status"] != "unreviewed_draft" and not record["human_reviewers"]:
            raise ValueError(f"Reviewed record must list human_reviewers: {record['id']}")
        group = record["scenario_group"]
        if group in group_splits and group_splits[group] != record["split"]:
            raise ValueError(f"Scenario leakage across splits: {group}")
        group_splits[group] = record["split"]

    for split in ("train", "validation", "test"):
        present = {r["labels"][0] for r in records if r["split"] == split}
        if present != set(LABELS):
            missing = sorted(set(LABELS) - present)
            raise ValueError(f"Missing class coverage in {split}: {missing}")

    matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(
        [r["text"] for r in records]
    )
    similarities = (matrix @ matrix.T).toarray()
    warnings = []
    for i, j in zip(*np.where(np.triu(similarities, 1) >= 0.65), strict=True):
        if records[i]["split"] == records[j]["split"]:
            continue
        score = float(similarities[i, j])
        if score >= 0.90:
            raise ValueError(f"Near-duplicate cross-split leakage: {records[i]['id']}, {records[j]['id']}")
        warnings.append({
            "left": records[i]["id"],
            "right": records[j]["id"],
            "similarity": round(score, 6),
        })

    v1_overlap_warnings = []
    if check_v1_overlap:
        if v1_records is None and V1_DATA_PATH.exists():
            v1_records = read_records(V1_DATA_PATH)
        if v1_records:
            v1_texts = {" ".join(re.findall(r"\w+", r["text"].casefold())) for r in v1_records}
            for rec in records:
                norm = " ".join(re.findall(r"\w+", rec["text"].casefold()))
                if norm in v1_texts:
                    raise ValueError(f"v0.2 expansion duplicates v0.1 text: {rec['id']}")
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
            all_mat = vec.fit_transform([r["text"] for r in records] + [r["text"] for r in v1_records])
            cross = (all_mat[: len(records)] @ all_mat[len(records) :].T).toarray()
            for i, j in zip(*np.where(cross >= 0.70), strict=True):
                score = float(cross[i, j])
                if score >= 0.90:
                    raise ValueError(
                        f"Near-duplicate leakage into v0.1: {records[i]['id']} vs {v1_records[j]['id']}"
                    )
                v1_overlap_warnings.append({
                    "v2_id": records[i]["id"],
                    "v1_id": v1_records[j]["id"],
                    "similarity": round(score, 6),
                })

    return {
        "records": len(records),
        "scenario_groups": len(group_splits),
        "splits": dict(Counter(r["split"] for r in records)),
        "labels": dict(Counter(label for r in records for label in r["labels"])),
        "language_varieties": dict(Counter(r["language_variety"] for r in records)),
        "phenomena": dict(Counter(tag for r in records for tag in r["phenomena"])),
        "review_status": dict(Counter(r["review_status"] for r in records)),
        "human_reviewed": sum(
            1 for r in records if r["review_status"] != "unreviewed_draft" and r["human_reviewers"]
        ),
        "cross_split_similarity_warnings": warnings,
        "v1_overlap_warnings": v1_overlap_warnings,
        "notice": "Owner-reviewed by Isaac Emmanuel; independent multi-annotator agreement is still pending.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and validate NCID v0.2 dataset.")
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    if args.build:
        build_v2_draft(reviewed_by_owner=True)
        build_combined_v2()
    expansion = read_records(V2_DATA_PATH)
    exp_result = validate_v2(expansion, check_v1_overlap=True)
    exp_result["dataset_sha256"] = digest(V2_DATA_PATH)
    V2_VALIDATION_PATH.write_text(json.dumps(exp_result, indent=2) + "\n")

    combined = read_records(V2_COMBINED_PATH)
    comb_result = validate_v2(combined, check_v1_overlap=False)
    comb_result["dataset_sha256"] = digest(V2_COMBINED_PATH)
    V2_COMBINED_VALIDATION_PATH.write_text(json.dumps(comb_result, indent=2) + "\n")
    print(json.dumps({"expansion": exp_result, "combined_v0_2": comb_result}, indent=2))


if __name__ == "__main__":
    main()
