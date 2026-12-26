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
- code-switching
size_categories:
- n<1K
pretty_name: NCID v0.2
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

# NCID: Nigerian Commerce Intent Dataset (v0.2)

Created by [Isaac Emmanuel](https://nsisong.com) of [Nsisong Labs](https://nsisonglabs.com). Release v0.2, 2026-12-26. Collated and reviewed by the creator.

- **Live Edge Playground & API:** https://ncid.nsisonglabs.com and https://ncid.nsisong.com
- **Source Repository:** https://github.com/1cbyc/ncid
- **v0.2 Benchmark Report:** `docs/BENCHMARK-v0.2.md` and `reports/v0.2-benchmark.json`

## Intended use

A grouped-split research benchmark for message-level buyer-intent classification, multi-intent routing, and Nigerian commerce entity extraction in Nigerian English (`en-NG`), Nigerian Pidgin (`pcm`), and code-switched text (`code_switched`). Intended for reproducible evaluation, model comparison, and interactive exploration. Not suitable for unattended order execution, payments, or refunds.

## Composition

**408 owner-reviewed records** across **204 grouped scenarios** (combining the 216 archived v0.1 records with 192 newly reviewed v0.2 expansion records):

- `train.jsonl`: 192 single-label records (16 per class)
- `validation.jsonl`: 48 single-label records (4 per class)
- `test.jsonl`: 96 single-label records (8 per class)
- `challenge.jsonl`: 72 multi-intent records

Language varieties: 204 `en-NG`, 188 `pcm`, 16 `code_switched`. Phenomena tags cover shorthand, code-switching, negation, Nigerian delivery locations, typos, bulk orders, price haggling, payment channels, and multi-intent combinations. Paired scenario groups never cross splits, and automated validation confirmed zero cross-split leakage warnings.

## Measured v0.2 baselines (96 held-out test messages)

| Model | Val Macro F1 | Test Macro F1 | Test Accuracy | 95% Bootstrap CI (Test F1) |
| --- | ---: | ---: | ---: | --- |
| majority | 0.0128 | 0.0128 | 8.3% | [0.0051, 0.0212] |
| tfidf_cnb | 0.4014 | 0.4843 | 52.1% | [0.3830, 0.5572] |
| tfidf_logreg | 0.4792 | 0.5607 | 57.3% | [0.4588, 0.6346] |
| tfidf_sgd_log (selected) | 0.5102 | 0.5627 | 58.3% | [0.4636, 0.6407] |
| tfidf_calibrated_svc | 0.4753 | 0.5943 | 60.4% | [0.4790, 0.6795] |

One-vs-rest lexical multi-label classification on the 72-message challenge split achieved `0.7422` micro F1, `0.6172` macro F1, `31.9%` exact match, and `0.0764` Hamming loss.

## Provenance and limitations

All 408 records were collated and reviewed by [Isaac Emmanuel](https://nsisong.com). Independent multi-annotator agreement (IAA) has not been measured yet. No private customer conversations or personally identifiable data are included.

## Licensing

- **Dataset text, scenario sources, and annotations:** CC BY 4.0 (`LICENSE`)
- **Code, schemas, and documentation:** Apache-2.0 (`CODE-LICENSE`)

Suggested attribution: "NCID: Nigerian Commerce Intent Dataset, Isaac Emmanuel of Nsisong Labs, v0.2, https://github.com/1cbyc/ncid."
