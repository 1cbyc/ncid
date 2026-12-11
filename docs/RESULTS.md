# NCID v0.1: measured pilot results

This run uses 216 collated pilot messages and labels reviewed by [Isaac Emmanuel](https://nsisong.com). The single-label test has 48 messages in 24 scenario groups, with four messages per class. These results describe this v0.1 pilot only.

## Comparison

| Model | Validation macro F1 | Test macro F1 | Test accuracy |
| --- | ---: | ---: | ---: |
| majority | 0.013 | 0.013 | 8.3% |
| tfidf | 0.334 | 0.414 | 43.8% |
| minilm | 0.381 | 0.541 | 56.2% |

The frozen multilingual MiniLM encoder was selected using validation macro F1, before reporting test scores. Only the logistic classification head was fitted; the encoder was not fine-tuned. No hyperparameters were tuned on the test set.

No tested threshold met the validation rule of at least six accepted examples and 80% accepted accuracy. At 0.20, MiniLM accepted nine validation examples and got seven right. Higher tested thresholds accepted none. The fallback threshold is 0.60, with zero accepted test predictions. The demo marks every reading uncertain whenever no threshold qualifies. Scores are not calibrated probabilities of correctness.

## Per-label results for the selected model

| Label | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| availability | 0.333 | 0.250 | 0.286 | 4 |
| bargaining | 0.333 | 0.250 | 0.286 | 4 |
| cancellation | 0.500 | 1.000 | 0.667 | 4 |
| delivery_enquiry | 0.500 | 0.750 | 0.600 | 4 |
| needs_context | 0.429 | 0.750 | 0.545 | 4 |
| order_tracking | 1.000 | 0.250 | 0.400 | 4 |
| out_of_scope | 1.000 | 0.250 | 0.400 | 4 |
| payment_enquiry | 0.750 | 0.750 | 0.750 | 4 |
| price_enquiry | 0.750 | 0.750 | 0.750 | 4 |
| product_details | 0.600 | 0.750 | 0.667 | 4 |
| purchase_intent | 0.667 | 0.500 | 0.571 | 4 |
| refund_request | 0.667 | 0.500 | 0.571 | 4 |

## Language slices

These are proposed language-variety labels, not verified speaker identities. Each slice contains only 24 test messages.

| Proposed variety | Accuracy | Macro F1 |
| --- | ---: | ---: |
| en-NG | 54.2% | 0.462 |
| pcm | 58.3% | 0.545 |

Do not interpret the small slice difference as evidence that one language is handled better in broad production use. Each slice has only 24 paired test messages.

## Failures worth reviewing

| Message | Proposed label | Selected model prediction |
| --- | --- | --- |
| That shoe money wey you write, tax don join am? | price_enquiry | bargaining |
| I am buying six bags; can you give me a bulk discount? | bargaining | price_enquiry |
| Please remove the extra five hundred from the total. | bargaining | cancellation |
| Abeg comot that extra five hundred for the money. | bargaining | refund_request |
| Has the black backpack sold out? | availability | delivery_enquiry |
| The black backpack don finish? | availability | product_details |
| When una go get that baby cereal again? | availability | needs_context |
| This inverter fit carry fridge? | product_details | availability |

The request to remove an extra charge is itself a useful annotation question: without more context, it may mean bargaining or correcting an overcharge. That uncertainty must be adjudicated, not silently relabeled to improve a score. Availability, delivery, and product-capability boundaries also need more independently reviewed examples. The published v0.1 text and measurements stay unchanged.

## Multi-intent challenge

The classifier predicts one label. Top-one membership means that prediction appears anywhere in the proposed label list; it does not measure whether all intents were detected.

| Model | Top-one membership, 24 challenge messages |
| --- | ---: |
| majority | 25.0% |
| tfidf | 87.5% |
| minilm | 83.3% |

## Reproduce and inspect

Run the commands in README. The dataset hash, dependency-lock hash, evaluation source hashes, pinned encoder revision, environment, predictions, and confusion matrices are in `reports/evaluation.json`. `reports/selection.json` preserves the validation selection. Package downloads are not part of the measured model run. The experiment used local CPU with two PyTorch threads and no paid inference API.

The next step is independent fluent-speaker review to measure inter-annotator agreement, beginning with the training-only starter batch. Use future validation data for model changes and expand the held-out test set before making stronger claims. More compute does not resolve small test support.
