# ADR-005: Review workbench, v0.2 draft pool, calibration, and edge demo

## Status

Implemented and locally verified. Independent fluent-speaker review, v0.2 adjudication, and live Cloudflare deployment remain pending.

## Context

NCID v0.1 established a 216-record owner-reviewed pilot and an isolated training pipeline (`ADR-004`), but four practical gaps blocked further progress:

1. Independent multi-annotator review relied on manual CSV editing without built-in inter-annotator agreement (IAA) metrics.
2. Small pilot test support (4 messages per class) prevented meaningful abstention threshold selection and calibration analysis.
3. Multi-intent messages were evaluated only with top-one membership from a single-label head.
4. Hosted Docker demo deployment on Hugging Face Spaces was blocked by HTTP 402.

## Decision

1. **IAA metrics and local review workbench**: Add `ncid/iaa.py` (pairwise Cohen's kappa, multi-rater Fleiss' kappa, Jaccard set agreement, and adjudication-keyed disagreement reports) and `ncid/review_app.py` (local FastAPI + static `web/review.*` workbench supporting starter worksheets, blinded worksheets, and v0.2 draft pools without mutating source files).
2. **Strict v0.2 draft schema and candidate pool**: Define `data/schema-v0.2.json` and `ncid/data_v2.py` to separate `unreviewed_draft` (`ai_draft_unreviewed`, `human_reviewers: []`) from reviewed releases. Author 192 unreviewed draft candidates across 96 grouped scenarios (`data/v0_2_draft_scenarios.tsv`) covering shorthand, code-switching, negation, delivery locations, and 48 multi-intent cases, verified for zero overlap with v0.1.
3. **Calibration, multi-label routing, and encoder registry**: Add `ncid/modeling.py` with validation-fitted temperature scaling (`TemperatureScaler`, ECE, and multiclass Brier score), a one-vs-rest `MultiLabelIntentClassifier` reporting micro/macro F1, exact match, and Hamming loss, and `ENCODER_REGISTRY` documenting African-language and multilingual candidates (`AfroXLMR`, `AfriBERTa`, `multilingual-e5-small`).
4. **Zero-server-cost Cloudflare Workers edge demo**: Add `ncid/export_edge.py` and `edge-demo/` to run the v0.1 lexical single-label, temperature-calibrated, and multi-label classifiers directly in TypeScript on Cloudflare Workers with strict CSP, `no-store` API headers, and Workers observability/traces enabled.

## Evidence

- `ncid/data_v2.py` built and validated 192 `unreviewed_draft` candidates (96 scenario groups) with zero cross-split similarity warnings and zero v0.1 overlap warnings.
- Temperature scaling fitted on the 24 v0.1 validation messages selected `T = 0.305397`, reducing validation ECE from `0.265686` to `0.163670` and Brier score from `0.852730` to `0.750743`. Because validation size is 24, calibrated scores remain tentative.
- The one-vs-rest lexical multi-label classifier achieved `0.613333` micro F1, `0.495238` macro F1, `0.083333` exact match, and `0.100694` Hamming loss on the 24-message v0.1 challenge split (threshold `0.35` tuned on validation).
- Edge weight export (`edge-demo/src/model-weights.json`, 1.31 MB) matched scikit-learn probabilities within `1e-4` in automated tests and matched TypeScript inference outputs cleanly.
- `edge-demo` passed `tsc --noEmit` and `wrangler deploy --dry-run`. Live deployment requires `wrangler login` in the operator's Cloudflare account.

## Consequences

The v0.1 pilot dataset and its recorded evaluation reports remain untouched. Do not treat `data/v0_2_draft.jsonl` as a benchmark until human review and independent adjudication are completed and recorded.

Work by [Isaac Emmanuel](https://nsisong.com) of [Nsisong Labs](https://nsisonglabs.com). Code and documentation remain Apache-2.0; dataset text remains CC BY 4.0.
