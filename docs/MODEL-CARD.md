# NCID pilot classifier

Created by [Isaac Emmanuel](https://nsisong.com) of [Nsisong Labs](https://nsisonglabs.com). Apache-2.0 applies to the original NCID classification head and code. The frozen sentence encoder remains subject to its original Apache-2.0 terms and is downloaded from its publisher, not redistributed as an NCID-trained encoder.

## What was trained

A balanced logistic regression head was fitted to normalized embeddings of 120 synthetic training messages. The encoder is `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`. It was not fine-tuned. Validation selected this approach over a word/character TF-IDF logistic baseline.

The model predicts one of ten commerce intents or the `needs_context` / `out_of_scope` routing outcomes. It does not return a complete set of intents. The demo abstains from a confident reading when validation cannot establish a threshold; the v0.1 run found no qualifying threshold.

## Evidence and limitations

Test macro F1 was 0.541 and accuracy was 56.3% on 48 AI-generated, human-unreviewed messages. See [results](RESULTS.md) and the full JSON report for errors and per-label supports. No real customer performance, robustness, or calibrated confidence is established. Every class has only four test records. Proposed Nigerian English and Pidgin renderings have not been checked by fluent reviewers.

Use this model to inspect the pipeline and study failures. Do not use it to execute purchases, cancel orders, issue refunds, or make consequential customer decisions. Do not submit private customer data to the demo.

## Artifacts and loading

`python -m ncid.evaluate --encoder` produces a trusted local `artifacts/demo.joblib` bundle containing the fitted head and selection metadata. The frozen encoder is fetched at the recorded revision. The bundle checks the current dataset hash before prediction. Joblib is Python serialization: never load an artifact from an untrusted source.

`python -m ncid.package_release` creates a manifest-verified demo bundle. This model card does not imply a published model repository or a live Hugging Face Space. Local and hosted verification are separate.
