---
license: cc-by-4.0
language:
- en
- pcm
task_categories:
- text-classification
tags:
- synthetic
- nigeria
- commerce
- human-unreviewed
size_categories:
- n<1K
pretty_name: NCID synthetic pilot v0.1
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

Created by [Isaac Emmanuel](https://nsisong.com) of [Nsisong Labs](https://nsisonglabs.com). Pilot v0.1, 2026-12-11. **Entirely AI-generated; zero human-reviewed records.**

## Intended use

A small engineering pilot for message-level buyer-intent classification in Nigerian English and Nigerian Pidgin. Intended for testing annotation policies, reproducible evaluation, and an exploratory demo. Not suitable for unattended order handling, payments, refunds, or claims of real-world Nigerian-market accuracy.

## Composition

216 records: 192 single-label messages covering ten commerce intents and two routing outcomes, plus 24 multi-intent challenge messages. There are 108 scenario groups, each with two AI-proposed English/Pidgin renderings. Language-variety labels and equivalence are unverified. No claim is made that these varieties exhaust Nigerian commerce language or represent speakers, regions, literacy levels, or market frequencies.

The single-label partition has 120 train, 24 validation, and 48 test records. Each class has 10/2/4 records respectively. All 24 multi-intent messages belong to a separate challenge split and are never used for training or model selection. Balance is an artificial design choice, not a measured distribution.

## Origin and provenance

An OpenAI Codex assistant authored the original text pairs in `data/scenarios.tsv` during the project chat, following `docs/ANNOTATION.md`. No private customer/company conversations, scraped messages, paid API generation, or external corpora were imported. `ncid.data` deterministically expands those rows into JSONL with generation batch/date, proposed labels, language variety, scenario ID, split, and review status. The assistant's exact serving-model build, sampling seed, and token probabilities were not available; the committed source corpus, not an unreproducible model prompt, is the reproducibility boundary.

AI checks and schema validation do not constitute human review. `human_reviewers` is empty for every record. A fluent-speaker review and independent annotation pass remain necessary. No inter-annotator agreement was measured.

## Fields and labels

See `data/schema.json` for required fields and `docs/ANNOTATION.md` for label boundaries. `labels` is always a list. The baseline predicts a single label; a list of multiple labels does not imply that the model supports multilabel classification. `annotation_note` records special handling but is not a reviewer decision. Input text is capped at 500 characters in this release.

## Splits and leakage checks

Groups are sorted within each class by SHA-256 of a fixed seed prefix and scenario ID, then assigned 5/1/2 groups to train/validation/test. Paired renderings cannot cross partitions. Validation rejects normalized duplicates and cross-split character-ngram cosine similarity >= 0.90; pairs >= 0.65 are reported for review. These checks cannot guarantee semantic independence. Generic intent phrases recur, and the same AI author created all partitions with knowledge of the task. No blind or independently sourced test set exists.

## Evaluation and limits

`reports/evaluation.json` contains measured metrics, per-label supports, confusion matrices, language slices, predictions, and errors. `reports/selection.json` records validation-only selection and the tentative abstention threshold. `docs/architecture/adr-001-grouped-evaluation.md` specifies the protocol. Test support is only four examples per class, with only two independent scenario groups per class. Do not use this pilot for broad model rankings or population-level confidence claims.

Limitations include templated wording, artificial class balance, few products/locations, no authentic spelling distribution, no speech, no image context, limited negation, and few adversarial or ambiguous examples. The Pidgin renderings may be unnatural or inaccurate. Conditional refund language appears in the multi-intent challenge and needs annotation-policy review. Pretraining overlap with common phrases cannot be ruled out.

## Review and changes

For the next version, fluent reviewers should independently annotate a shuffled blinded export, adjudicate disagreements, and record reviews against the exact dataset hash. Changes to labels, text, or splits require a new version and rerun. Preserve v0.1 as a historical unreviewed pilot. Never silently relabel test failures to improve scores.

## Licensing

The original dataset messages, scenario source, and annotations are licensed under CC BY 4.0, approved by [Isaac Emmanuel](https://nsisong.com) of [Nsisong Labs](https://nsisonglabs.com) on 2026-12-11. Attribute “NCID: Nigerian Commerce Intent Dataset, [Isaac Emmanuel](https://nsisong.com) of [Nsisong Labs](https://nsisonglabs.com), synthetic pilot v0.1” and link https://github.com/1cbyc/ncid and https://creativecommons.org/licenses/by/4.0/; indicate changes. Code, schemas, documentation, and the NCID classifier head use Apache-2.0. See LICENSE, data/LICENSE, NOTICE, and docs/LICENSING-PROPOSAL.md for scope. Third-party models and dependencies retain their own terms.

## Reproduce from the dataset bundle

The Hugging Face bundle includes the original data, evaluation modules, and dependency lock, so this comparison can be rerun without access to the GitHub repository. From the downloaded bundle, with Python 3.12 and uv:

```sh
uv sync --frozen --extra encoder
uv run --no-sync python -m ncid.data
uv run --no-sync python -m ncid.evaluate --encoder --output reports/reproduced
```

Keep the committed reports unchanged. The command writes new measurements under `reports/reproduced` and generates a local classifier artifact. The encoder is fetched from its publisher at the pinned revision. No paid inference API is used.
