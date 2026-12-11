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

See https://github.com/1cbyc/ncid for the dataset card, annotation policy, measured results, reproducibility instructions, and applicable license terms. The demo uses a locally fitted classifier and, if selected on validation, a pinned third-party sentence encoder. It does not call paid inference APIs.

Deployment is pending repository write access. Do not present this prepared bundle as a live Space until its build and prediction endpoint have been verified.
