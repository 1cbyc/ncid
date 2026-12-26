import argparse
import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

from ncid.data import LABELS


def _parse_labels(raw: str) -> tuple[str, ...]:
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items:
        return ()
    if not set(items) <= set(LABELS):
        unknown = sorted(set(items) - set(LABELS))
        raise ValueError(f"Unknown label(s) in review CSV: {', '.join(unknown)}")
    if len(items) > 1 and {"needs_context", "out_of_scope"}.intersection(items):
        raise ValueError(f"Exclusive routing label combined with other labels: {raw}")
    return tuple(sorted(set(items)))


def load_blind_review(path: Path) -> dict[str, dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"review_id", "independent_labels"}
        if not reader.fieldnames or not required <= set(reader.fieldnames):
            raise ValueError(f"Missing required columns in blind review CSV: {path}")
        records: dict[str, dict] = {}
        for row in reader:
            review_id = (row.get("review_id") or "").strip()
            if not review_id:
                continue
            labels = _parse_labels(row.get("independent_labels") or "")
            if not labels:
                continue
            records[review_id] = {
                "labels": labels,
                "label_key": "+".join(labels),
                "reviewer_id": (row.get("reviewer_id") or path.stem).strip() or path.stem,
                "review_date": (row.get("review_date") or "").strip(),
                "naturalness": (row.get("naturalness") or "").strip(),
                "language_variety": (row.get("language_variety") or "").strip(),
                "notes": (row.get("notes") or "").strip(),
            }
    return records


def fleiss_kappa(ratings_by_item: list[list[str]], categories: list[str]) -> float | None:
    if not ratings_by_item or len(categories) < 2:
        return None
    n_items = len(ratings_by_item)
    n_raters = len(ratings_by_item[0])
    if n_raters < 2 or any(len(row) != n_raters for row in ratings_by_item):
        return None
    cat_index = {cat: idx for idx, cat in enumerate(categories)}
    matrix = np.zeros((n_items, len(categories)), dtype=float)
    for item_idx, labels in enumerate(ratings_by_item):
        for label in labels:
            matrix[item_idx, cat_index[label]] += 1.0
    p_j = matrix.sum(axis=0) / (n_items * n_raters)
    p_i = (np.sum(matrix * matrix, axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = float(np.mean(p_i))
    p_e = float(np.sum(p_j * p_j))
    if np.isclose(1.0 - p_e, 0.0):
        return 1.0 if np.isclose(p_bar, 1.0) else 0.0
    return float((p_bar - p_e) / (1.0 - p_e))


def compute_iaa(
    review_paths: list[Path],
    adjudication_key_path: Path | None = None,
) -> dict:
    if len(review_paths) < 2:
        raise ValueError("Provide at least two independent review CSV files to compute IAA")
    key = json.loads(adjudication_key_path.read_text()) if adjudication_key_path else {}
    reviewers: dict[str, dict[str, dict]] = {}
    for index, path in enumerate(review_paths, start=1):
        parsed = load_blind_review(path)
        if not parsed:
            raise ValueError(f"No completed annotations found in {path}")
        first_reviewer = next(iter(parsed.values()))["reviewer_id"]
        name = first_reviewer if first_reviewer not in reviewers else f"{first_reviewer}_{index}"
        reviewers[name] = parsed

    reviewer_names = list(reviewers.keys())
    shared_ids = sorted(set.intersection(*(set(data.keys()) for data in reviewers.values())))
    if not shared_ids:
        raise ValueError("No overlapping annotated review_ids across provided reviewers")

    pairwise = []
    for left, right in combinations(reviewer_names, 2):
        left_keys = [reviewers[left][rid]["label_key"] for rid in shared_ids]
        right_keys = [reviewers[right][rid]["label_key"] for rid in shared_ids]
        exact = float(np.mean([a == b for a, b in zip(left_keys, right_keys, strict=True)]))
        jaccards = []
        for rid in shared_ids:
            a = set(reviewers[left][rid]["labels"])
            b = set(reviewers[right][rid]["labels"])
            jaccards.append(len(a & b) / len(a | b))
        unique_classes = sorted(set(left_keys) | set(right_keys))
        if len(unique_classes) < 2:
            kappa = 1.0 if exact == 1.0 else 0.0
        else:
            kappa = float(cohen_kappa_score(left_keys, right_keys, labels=unique_classes))
        pairwise.append({
            "reviewers": [left, right],
            "shared_items": len(shared_ids),
            "exact_agreement": round(exact, 6),
            "mean_jaccard": round(float(np.mean(jaccards)), 6),
            "cohen_kappa": round(kappa, 6),
        })

    ratings_matrix = [[reviewers[name][rid]["label_key"] for name in reviewer_names]
                      for rid in shared_ids]
    all_categories = sorted({label for row in ratings_matrix for label in row})
    fleiss = fleiss_kappa(ratings_matrix, all_categories)

    disagreements = []
    unanimous = 0
    per_label_counts: Counter[str] = Counter()
    per_label_unanimous: Counter[str] = Counter()
    for rid in shared_ids:
        assignments = {name: list(reviewers[name][rid]["labels"]) for name in reviewer_names}
        unique_sets = {tuple(val) for val in assignments.values()}
        for labels in assignments.values():
            for lbl in labels:
                per_label_counts[lbl] += 1
        if len(unique_sets) == 1:
            unanimous += 1
            for lbl in next(iter(unique_sets)):
                per_label_unanimous[lbl] += 1
        else:
            entry = {
                "review_id": rid,
                "assignments": assignments,
                "notes": {name: reviewers[name][rid]["notes"]
                          for name in reviewer_names if reviewers[name][rid]["notes"]},
            }
            if rid in key:
                entry["record_id"] = key[rid]["record_id"]
                entry["original_labels"] = key[rid]["current_labels"]
            disagreements.append(entry)

    per_label = {}
    for label in LABELS:
        mentions = per_label_counts[label]
        if mentions:
            per_label[label] = {
                "mentions": mentions,
                "unanimous_items": per_label_unanimous[label],
            }

    return {
        "reviewers": reviewer_names,
        "shared_items": len(shared_ids),
        "unanimous_items": unanimous,
        "unanimous_rate": round(unanimous / len(shared_ids), 6),
        "fleiss_kappa": round(fleiss, 6) if fleiss is not None else None,
        "pairwise": pairwise,
        "per_label": per_label,
        "disagreement_count": len(disagreements),
        "disagreements": disagreements,
        "notice": "Measures agreement across provided independent reviewer CSVs only. "
                  "Adjudicate disagreements before promoting labels to a new dataset version.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute inter-annotator agreement for NCID reviews.")
    parser.add_argument("--reviews", nargs="+", required=True, type=Path)
    parser.add_argument("--key", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = compute_iaa(args.reviews, args.key)
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered)


if __name__ == "__main__":
    main()
