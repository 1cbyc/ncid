# NCID v0.2: measured benchmark results

Owner: [Isaac Emmanuel](https://nsisong.com) of [Nsisong Labs](https://nsisonglabs.com).

NCID v0.2 expands the owner-reviewed corpus from 216 to **408 records** across **204 grouped scenarios** (`en-NG`, `pcm`, and `code_switched`): 192 training, 48 validation, 96 held-out test (8 per class), and 72 multi-intent challenge messages. Paired scenario variants never cross splits, and zero cross-split or v0.1 leakage warnings occurred.

All 408 records are collated and reviewed by Isaac Emmanuel; independent multi-annotator agreement (IAA) is still pending. The historical v0.1 dataset and its recorded evaluation remain untouched.

## Single-label comparison (96 held-out test messages)

| Model | Val Macro F1 | Test Macro F1 | Test Accuracy | 95% Bootstrap CI (Test F1) |
| --- | ---: | ---: | ---: | --- |
| majority | 0.0128 | 0.0128 | 8.3% | [0.0051, 0.0212] |
| tfidf_cnb | 0.4014 | 0.4843 | 52.1% | [0.3830, 0.5572] |
| tfidf_logreg | 0.4792 | 0.5607 | 57.3% | [0.4588, 0.6346] |
| tfidf_sgd_log (selected) | 0.5102 | 0.5627 | 58.3% | [0.4636, 0.6407] |
| tfidf_calibrated_svc | 0.4753 | 0.5943 | 60.4% | [0.4790, 0.6795] |

On v0.1 (48 test messages), TF-IDF logistic regression scored 0.414 test macro F1 and frozen MiniLM scored 0.541. Expanding to 408 owner-reviewed records lifted pure lexical TF-IDF logistic regression to 0.5607 (+14.7 points) and calibrated LinearSVC to 0.5943.

## Calibration (validation-fitted temperature scaling)

Fitting temperature scaling (`T = 0.274833`) on the 48 v0.2 validation records reduced validation ECE from `0.3724` to `0.1258` and validation Brier score from `0.8113` to `0.6055`.

## Multi-intent challenge (72 messages)

One-vs-rest lexical multi-label classification (threshold `0.35` tuned on validation):

| Metric | v0.1 (24 msgs) | v0.2 (72 msgs) |
| --- | ---: | ---: |
| Micro F1 | 0.6133 | 0.7422 |
| Macro F1 | 0.4952 | 0.6172 |
| Subset Exact Match | 8.3% | 31.9% |
| Hamming Loss | 0.1007 | 0.0764 |

## Reproduce

```sh
python -m ncid.data_v2 --build
python -m ncid.benchmark
python -m ncid.export_edge
```

Full machine-readable measurements, per-label F1, language slices, phenomenon slices, and risk-coverage curves are in `reports/v0.2-benchmark.json`.
