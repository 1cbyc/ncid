# ADR-004: Isolate training experiments from the pilot release

## Status

Local CPU smoke verified. CUDA dependencies resolved; GPU execution remains unverified.

## Context

The v0.1 evaluator reads every split and writes the demo artifacts even when its report directory changes. Reusing it for encoder fine-tuning could overwrite the published pilot or expose historical test examples during development.

## Decision

Use a separate preparation command to export only training and validation records. Bind those files, the schema and immutable encoder revision in a manifest. The experiment runner rejects modified inputs, wrong split membership, cross-split scenario groups, duplicate text, missing class coverage and severe lexical overlap. Lexical checks do not establish semantic independence.

New output directories must be inside `artifacts/experiments`; existing directories cannot be reused. The runner fits majority and word/character TF-IDF baselines, then optionally a frozen MiniLM head and a bounded encoder-training smoke test. The historical evaluator and its outputs are unchanged.

The smoke updates the mean-pooled encoder and a twelve-class linear head using cross-entropy. It uses 24 training messages, seed 42, batch size four, maximum length 128, learning rate 2e-5 and ten optimizer steps per trajectory. A checkpoint after step five contains model, optimizer, scheduler, Torch RNG and batch-order state. A resumed trajectory is compared with an uninterrupted one, then the exported encoder and head are reloaded. Absolute prediction tolerance is 1e-6. These checks establish pipeline behavior, not classification quality.

A separate training bundle uses an explicit file allowlist. It includes only train/validation inputs, required Python modules, licenses and the CUDA build definition. It contains no historical test/challenge data. The container uses a digest-pinned Python base, a separate hash-locked CUDA dependency set and a one-hour process deadline. A cloud instance requires an external lifetime controller; killing the training process does not stop instance billing.

## Usage

From the repository root with the encoder dependencies installed and the pinned model cached:

```sh
python -m ncid.experiment prepare --output artifacts/experiments/smoke-inputs
python -m ncid.experiment run --inputs artifacts/experiments/smoke-inputs \
  --output artifacts/experiments/smoke-cpu --mode encoder-smoke --device cpu
python -m ncid.package_experiment --inputs artifacts/experiments/smoke-inputs \
  --output artifacts/experiments/smoke-context
```

Use `--mode lexical` to run without Torch. Encoder loading is offline and refuses an uncached revision. Run training in a filesystem boundary where historical inputs are absent or denied. On Linux, use only the allowlisted context and required model cache, rather than mounting the whole checkout. GPU validation requires an NVIDIA driver compatible with the locked CUDA runtime and a container runtime that exposes the GPU. Lock resolution alone does not verify that environment.

## Evidence

The final local CPU run completed in 37.4 seconds after an earlier successful 49.3-second run. Encoder parameter hashes changed. Resumed and uninterrupted encoder hashes matched; resume and reload prediction differences were both zero. The operating-system sandbox denied reads of the historical dataset and reports during training. All 216 source records remain AI-generated and human-unreviewed.

Validation macro F1 was 0.012821 for majority, 0.334127 for TF-IDF and 0.380952 for the frozen encoder, reproducing the pilot validation baselines. The ten-step encoder smoke scored 0.107143. This small training run is not an efficacy experiment, and no candidate was promoted. No historical test/challenge evaluation or threshold selection was performed. Scores remain uncalibrated.

## Consequences

A successor efficacy comparison needs reviewed training data, independently authored held-out examples, adjudication and protected scenario groups. Model and threshold selection use validation only. The pilot test remains archival evidence. Synthetic generation provenance survives human review; only actual human sign-off changes review status.

Work by [Isaac Emmanuel](https://nsisong.com) of [Nsisong Labs](https://nsisonglabs.com). NCID code remains Apache-2.0 and data remains CC BY 4.0; upstream model terms apply separately.
