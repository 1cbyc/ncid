# ADR-001: Keep related scenarios together and select models on validation

## Status

Accepted for the unreviewed v0.1 pilot, 2026-12-11. Protocol written before model fitting.

## Context

Paired language variants can inflate scores if they cross splits. A small synthetic corpus also makes test-driven tuning especially misleading.

## Decision

1. Author eight independent scenario groups per label, each with one proposed Nigerian English and one proposed Nigerian Pidgin rendering. All messages are original synthetic AI output, not collected customer data. Add a separate multi-intent challenge set.
2. Keep every rendering in a scenario together. Sort each label's scenario IDs by SHA-256 of `ncid-v0.1:<scenario_id>`; assign five groups to train, one to validation, two to test. Challenge groups never enter training. Persist the assignment and dataset hash.
3. Reject invalid schema, duplicate IDs, normalized exact duplicates, mixed group splits, missing class coverage, false review status, and cross-split character-ngram cosine similarity >= 0.90. Report similarities >= 0.65 for future review. This catches some lexical leakage, not all semantic overlap. The author sees all generated examples, so the test is not independently authored or blind.
4. Train word (1,2) plus character (3,5) TF-IDF with balanced logistic regression, C=1, random_state=42. Fit vectorizers on train only. Compare a majority-class baseline and the frozen `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` encoder with the same logistic head. Resolve and save the encoder revision before loading. No encoder fine-tuning. Run on local CPU with two PyTorch threads.
5. Choose the demo model using validation macro F1 only, with TF-IDF winning ties. Select a tentative abstention threshold on validation from [0.20, 0.30, 0.40, 0.50, 0.60]: highest coverage among thresholds with >= 0.80 accepted accuracy and at least six accepted records; use 0.60 if none qualify. This is a heuristic, not calibrated confidence or a production safety guarantee.
6. Freeze selection before test reporting. Report macro F1, accuracy, per-label precision/recall/F1/support, confusion matrix, language-variety slices, errors, and selective coverage/accuracy. Report multi-intent top-one membership separately. Preserve predictions and data hashes. Tiny synthetic test sets cannot establish Nigerian-market generalisation.
7. Inspect measured errors, document priorities, and add regression tests for software defects. Do not tune against this test set or silently rewrite difficult test examples. Future model/data changes require a new independently authored test version and review.

The pretrained model's card lists Apache-2.0 and multilingual embeddings; it does not establish Nigerian Pidgin quality: https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 . Its third-party terms remain separate from NCID's permission-required terms.


## Trade-offs

The test has only two independent scenario groups per class. Grouping reduces one source of leakage but cannot establish semantic independence or naturalness. The same AI author produced all partitions.

## Consequences

Keep this version and its measurements unchanged. Collect fluent-speaker review and independently authored test examples before making stronger performance claims.
