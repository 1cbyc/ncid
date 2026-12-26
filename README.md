# NCID: Nigerian Commerce Intent Dataset

Created by [Isaac Emmanuel](https://nsisong.com) of [Nsisong Labs](https://nsisonglabs.com). An early research pilot for buyer-intent classification in Nigerian English and Nigerian Pidgin.

## Current status

NCID now includes both the archived **v0.1 pilot (216 records)** and the expanded **v0.2 owner-reviewed corpus (408 records, 204 grouped scenarios)** covering Nigerian English (`en-NG`), Nigerian Pidgin (`pcm`), and code-switched commerce messages, with multi-model benchmarking, temperature scaling, multi-intent routing, Nigerian commerce entity extraction, an IAA/review workbench, and a live Cloudflare Workers edge playground. All 408 records are collated and reviewed by [Isaac Emmanuel](https://nsisong.com); independent multi-annotator agreement (IAA) is still pending.

- **Live Edge Playground & API:** https://ncid.nsisonglabs.com and https://ncid.nsisong.com (OpenAPI spec at `/api/openapi.json`)
- **Dataset on Hugging Face:** https://huggingface.co/datasets/1cbyc/ncid
- **v0.2 Benchmark Report:** [docs/BENCHMARK-v0.2.md](docs/BENCHMARK-v0.2.md) and [reports/v0.2-benchmark.json](reports/v0.2-benchmark.json)
- **Verification & ADRs:** [docs/architecture/README.md](docs/architecture/README.md)

## Start here

- **Independent review:** review [24 training messages](docs/REVIEW-STARTER.md), using the editable CSV generated with `python -m ncid.review --starter`. Suggest wording or label refinements, or mark uncertain items. Blank rows stay unchanged.
- [Annotation policy](docs/ANNOTATION.md): ten commerce intents plus `needs_context` and `out_of_scope`.
- [Dataset card](docs/DATASET-CARD.md): provenance, splits, limitations, and licensing.
- [Experiment protocol](docs/architecture/adr-001-grouped-evaluation.md): fixed baselines, validation-only selection, and test reporting.
- [Measured results](docs/RESULTS.md): comparison, failures, and limitations.
- [Full evaluation report](reports/evaluation.json): per-label metrics, confusion matrices, slices, and predictions.
- [Public documentation boundary](docs/architecture/adr-002-public-artifacts.md): what ships in a release.

## Run locally

Python 3.12 and uv are required. The encoder comparison uses local CPU; no paid inference API is needed.

```sh
uv sync --frozen --extra encoder --extra dev
uv run --no-sync python -m ncid.data
uv run --no-sync pytest -q
uv run --no-sync python -m ncid.evaluate --encoder
uv run --no-sync uvicorn ncid.app:app --host 127.0.0.1 --port 7860 --no-access-log --limit-concurrency 8
```

Open http://127.0.0.1:7860. Use sample messages only and do not enter private customer data. The demo shows tentative readings and alternatives, never executes commerce actions, and does not persist input text. Scores are not calibrated confidence. Multiple intents are not fully detected by the single-label classifier.

For a lightweight lexical-only run, omit the encoder extra and `--encoder`, and use `--output reports/baseline-only`. This replaces local demo artifacts with the baseline; rerun the full comparison before release packaging. Only load trusted locally generated joblib files.

## Dataset structure

`data/scenarios.tsv` is the collated source. `data/pilot.jsonl` is its deterministic expansion, with provenance and owner-review metadata. `data/schema.json` defines the pilot format. There are 108 scenario groups with paired language renderings. Single-label splits contain 120 training, 24 validation, and 48 test records; 24 multi-intent messages form a separate challenge set. Paired variants never cross splits.

Validation checks structural correctness and lexical leakage. Do not interpret the small 48-message pilot test as a production benchmark. Independent multi-annotator agreement has not been measured yet.

## Prepare a release bundle

```sh
uv run --no-sync python -m ncid.package_release --output release/build/pilot
uv run --no-sync python -m ncid.verify_release release/build/pilot
```

Packaging selects public files explicitly and refuses to overwrite an existing bundle. Verification checks every listed file and rejects extra files, private paths, symlinks, and checksum changes. The dataset bundle includes the source and lock needed to reproduce the comparison. The Space bundle includes its own documentation.

## Licensing

[Isaac Emmanuel](https://nsisong.com) of [Nsisong Labs](https://nsisonglabs.com) approved **Apache-2.0** for original code, configuration, documentation, and trained NCID classifier heads, and **CC BY 4.0** for original dataset messages, scenario source, and annotations on 2026-12-11. See [LICENSE](LICENSE), [data/LICENSE](data/LICENSE), [NOTICE](NOTICE), and the [decision record](docs/LICENSING-PROPOSAL.md). Schemas are code artifacts. Copies of dataset text in reports retain the data license. Third-party encoder weights and dependencies retain their own licenses.

Suggested dataset attribution: “NCID: Nigerian Commerce Intent Dataset, [Isaac Emmanuel](https://nsisong.com) of [Nsisong Labs](https://nsisonglabs.com), pilot v0.1, https://github.com/1cbyc/ncid.” Link the license and indicate changes.
