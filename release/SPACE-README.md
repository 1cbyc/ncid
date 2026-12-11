---
title: NCID Intent Explorer
emoji: 🗨️
colorFrom: green
colorTo: yellow
license: apache-2.0
sdk: docker
app_port: 7860
short_description: Synthetic Nigerian commerce intent pilot, human-unreviewed
---

# NCID Intent Explorer

Created by [Isaac Emmanuel](https://nsisong.com) of [Nsisong Labs](https://nsisonglabs.com). This is an AI-generated, human-unreviewed research pilot. It is not a production customer-service system.

Enter invented buyer messages only. Predictions are single-label and may be wrong, especially for multiple intents or missing context. Scores are not calibrated confidence. The application does not save message text; hosting infrastructure may log request metadata.

Read the [dataset card](docs/DATASET-CARD.md), [annotation policy](docs/ANNOTATION.md), [measured results](docs/RESULTS.md), and [model card](docs/MODEL-CARD.md) in this bundle. Code and classifier terms are in [LICENSE](LICENSE); dataset terms are in [data/LICENSE](data/LICENSE). The demo uses a locally fitted classifier and, if selected on validation, a pinned third-party sentence encoder. It does not call paid inference APIs.

The dataset is [published](https://huggingface.co/datasets/1cbyc/ncid). Demo deployment is blocked by Hugging Face’s paid-plan requirement for Docker Spaces; no subscription has been purchased. Do not present this prepared bundle as a live Space until its build and prediction endpoint have been verified.
