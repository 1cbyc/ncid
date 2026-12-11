# NCID: Nigerian Commerce Intent Dataset

NCID is an early-stage project for identifying buyer intent in Nigerian English and Nigerian Pidgin commerce messages.

Created by [Isaac Emmanuel](https://nsisong.com) of [Nsisong Labs](https://nsisonglabs.com).

## Status

Project foundation only. No dataset, trained model, benchmark results, or Hugging Face release has been published yet.

## Goal

Build a documented dataset, reproducible intent-classification evaluation, and interactive demo that help developers understand commerce messages in a Nigerian context.

## Proposed first release

- An initial 200–300 original synthetic messages with explicit provenance and review status.
- Clear intent definitions and annotation guidance, including ambiguous and multi-intent messages.
- Separate training, validation, and test splits with duplicate and paraphrase leakage checks.
- A simple baseline and one model comparison, reporting per-intent results and failure cases.
- A Hugging Face dataset card and demonstration Space.

These are planning targets, not completed work or claims of representativeness.

## Candidate intents

Price enquiry, bargaining, product availability, product details, delivery enquiry, purchase intent, payment enquiry, order tracking, cancellation, and refund requests. The annotation guide will define how to handle ambiguous, unrelated, and multi-intent messages before data creation begins.

## Data principles

- Label synthetic and AI-assisted content honestly.
- Do not include private customer conversations or company data without explicit permission and appropriate handling.
- Record provenance, review status, and the rationale for uncertain labels.
- Preserve natural language variation without claiming to represent every Nigerian speaker or market.
- Publish measured results only; do not infer performance from illustrative examples.


## Licensing

No open-source or open-data license is granted at this stage. Release licensing will be decided before dataset distribution. Contact the repository owner for written permission to reuse original material; attribution is required for permitted reuse. Third-party material retains its own terms.
