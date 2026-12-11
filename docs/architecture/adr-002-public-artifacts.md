# ADR-002: Publish only selected research artifacts

## Status

Accepted, 2026-12-11.

## Context

A public research repository needs enough information to reproduce its results. It does not need private operational notes, credentials, account details, or reviewer working files.

## Decision

Keep public decisions in numbered ADRs under `docs/architecture/`. Exclude the private operations directory and review working directories from Git, Docker build contexts, and release bundles. The packager selects code, web assets, data, reports, and public documents from explicit lists; it never copies entire source directories. A release verifier rejects missing, extra, changed, symlinked, or private files. A publication check rejects tracked private paths and Git blobs containing references to private operational documents.

Dataset messages and annotations use CC BY 4.0. Code, schemas, documentation, and the classifier head use Apache-2.0. Keep third-party model terms separate. Each release includes a dataset hash, provenance, review status, metrics, and a file manifest. A prepared bundle is not a published or working hosted release.

## Trade-offs

An allowlist needs updating when a public document is added. That cost is preferable to accidentally publishing operational material. Git ignore rules alone cannot remove previously published history.

## Consequences

Check the index and history before pushing. Audit the packaged file list before upload. Keep human-review working files local, and publish reviewer information only with consent. Do not carry private operational notes into containers or Hugging Face repositories.
