---
license: cc-by-4.0
language:
- en
- pcm
task_categories:
- text-classification
tags:
- nigeria
- commerce
- nigerian-pidgin
- intent-classification
size_categories:
- n<1K
pretty_name: NCID pilot v0.1
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: validation
    path: validation.jsonl
  - split: test
    path: test.jsonl
  - split: challenge
    path: challenge.jsonl
---

# NCID: Nigerian Commerce Intent Dataset

Created by [Isaac Emmanuel](https://nsisong.com) of [Nsisong Labs](https://nsisonglabs.com). Pilot v0.1, 2026-12-11. Collated and reviewed by the creator.

## Intended use

A small engineering pilot for message-level buyer-intent classification in Nigerian English and Nigerian Pidgin. Intended for testing annotation policies, reproducible evaluation, and an exploratory demo. Not suitable for unattended order handling, payments, refunds, or claims of real-world Nigerian-market accuracy.

## Composition

216 records: 192 single-label messages covering ten commerce intents and two routing outcomes, plus 24 multi-intent challenge messages. There are 108 scenario groups, each with paired Nigerian English and Nigerian Pidgin renderings. No claim is made that these 216 messages exhaust Nigerian commerce language or represent all speakers, regions, literacy levels, or market frequencies.

The single-label partition has 120 train, 24 validation, and 48 test records. Each class has 10/2/4 records respectively. All 24 multi-intent messages belong to a separate challenge split and are never used for training or model selection. Balance is an artificial design choice, not a measured distribution.

## Origin and provenance

[Isaac Emmanuel](https://nsisong.com) collated and labeled the 108 scenario pairs in `data/scenarios.tsv` following `docs/ANNOTATION.md`. `ncid.data` deterministically expands those rows into JSONL with curation date, batch, labels, language variety, scenario ID, split, and owner review status. The committed source corpus is the reproducibility boundary.

All 216 records carry `review_status: "owner_reviewed"` and `human_reviewers: ["Isaac Emmanuel"]`. Independent second-annotator review and inter-annotator agreement remain planned for a future version.

## Fields and labels

See `data/schema.json` for required fields and `docs/ANNOTATION.md` for label boundaries. `labels` is always a list. The baseline predicts a single label; a list of multiple labels does not imply that the model supports multilabel classification. `annotation_note` records special handling but is not a reviewer decision. Input text is capped at 500 characters in this release.

## Splits and leakage checks

Groups are sorted within each class by SHA-256 of a fixed seed prefix and scenario ID, then assigned 5/1/2 groups to train/validation/test. Paired renderings cannot cross partitions. Validation rejects normalized duplicates and cross-split character-ngram cosine similarity >= 0.90; pairs >= 0.65 are reported for review. These checks cannot guarantee semantic independence across partitions because all 108 scenario groups come from the same collation batch. No blind or independently collected test set exists yet.

## Evaluation and limits

`reports/evaluation.json` contains measured metrics, per-label supports, confusion matrices, language slices, predictions, and errors. `reports/selection.json` records validation-only selection and the tentative abstention threshold. `docs/architecture/adr-001-grouped-evaluation.md` specifies the protocol. Test support is only four examples per class, with only two independent scenario groups per class. Do not use this pilot for broad model rankings or population-level confidence claims.

Limitations include small sample size, balanced class distribution, narrow product/location coverage, no speech or image context, limited negation, and few adversarial or ambiguous examples. Conditional refund language appears in the multi-intent challenge and merits annotation-policy review. Pretraining overlap with common phrases cannot be ruled out.

## Review and changes

For the next version, additional fluent reviewers should independently annotate a shuffled blinded export, adjudicate disagreements, and record reviews against the exact dataset hash. Changes to labels, text, or splits require a new version and rerun. Preserve v0.1 as a historical pilot baseline. Never silently relabel test failures to improve scores.

## Licensing

The original dataset messages, scenario source, and annotations are licensed under CC BY 4.0, approved by [Isaac Emmanuel](https://nsisong.com) of [Nsisong Labs](https://nsisonglabs.com) on 2026-12-11. Attribute “NCID: Nigerian Commerce Intent Dataset, [Isaac Emmanuel](https://nsisong.com) of [Nsisong Labs](https://nsisonglabs.com), pilot v0.1” and link https://github.com/1cbyc/ncid and https://creativecommons.org/licenses/by/4.0/; indicate changes. Code, schemas, documentation, and the NCID classifier head use Apache-2.0. See LICENSE, data/LICENSE, NOTICE, and docs/LICENSING-PROPOSAL.md for scope. Third-party models and dependencies retain their own terms.

## Reproduce from the dataset bundle

The Hugging Face bundle includes the original data, evaluation modules, and dependency lock, so this comparison can be rerun without access to the GitHub repository. From the downloaded bundle, with Python 3.12 and uv:

```sh
uv sync --frozen --extra encoder
uv run --no-sync python -m ncid.data
uv run --no-sync python -m ncid.evaluate --encoder --output reports/reproduced
```

Keep the committed reports unchanged. The command writes new measurements under `reports/reproduced` and generates a local classifier artifact. The encoder is fetched from its publisher at the pinned revision. No paid inference API is used.
