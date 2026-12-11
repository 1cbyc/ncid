# ADR-003: Separate local evidence from hosted release claims

## Status

Local pilot implemented; hosted release pending.

## Context

A working local prediction does not prove that a hosted container builds or that the model handles real customer conversations.

## Decision

Validate the data, test the implementation, and inspect the demo before packaging. Keep results tied to the exact dataset hash and dependency lock. Use CPU packages for this small comparison; GPU training is not justified by unreviewed data alone.

## Evidence

- 216 original synthetic records in 108 scenario groups. Zero human-reviewed records.
- Schema, duplicate, class coverage, group separation, and lexical similarity checks passed. No pair crossed the 0.65 cross-split lexical warning threshold. This does not establish semantic independence.
- Automated tests cover corrupt data, false review status, leakage, strict request inputs, request size limits, prediction thresholds, stale artifacts, review exports, and packaging.
- The local browser check covered desktop and a 390 x 844 simulated mobile viewport, blank-input errors, example messages, keyboard focus, predictions, and multi-intent limitations. The mobile page had no horizontal overflow. This was not a physical-device test.
- A stopped-server request produced a recoverable connection error. A temporary three-second delay around the real predictor verified disabled controls, read-only input, aria-busy, and recovery after completion.
- A clean lexical-only environment passed all 45 tests and built and verified the release bundle. The standalone dataset bundle reproduced the lexical baseline.
- The local Linux ARM64 container started as UID 1000 with a 2 GB memory limit and the pinned encoder cached offline. Health and four invalid-request cases passed. All 48 test labels matched the saved evaluation; the largest score difference was 0.00000012. This verifies runtime consistency, not additional model accuracy.
- Hosted deployment remains unverified. A prepared release bundle is not a live dataset or demo.

Measured model results are in `reports/evaluation.json`. No real-world accuracy or independent annotation agreement is claimed.

## Consequences

Call the local artifacts a synthetic research pilot. Call a Space live only after verifying its build and an actual prediction. Do not substitute deployment status for model evaluation or human review.
