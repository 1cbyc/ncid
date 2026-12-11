# Annotation policy v0.1

Owner: [Isaac Emmanuel](https://nsisong.com) of [Nsisong Labs](https://nsisonglabs.com). This policy is a provisional AI-assisted design, awaiting owner and fluent-speaker review.

## Task and users

NCID explores message-level routing for developers building Nigerian commerce assistants. Classify only the buyer's written message. Do not invent missing conversation context or execute an order. The current classifier predicts one of ten intents or two routing outcomes. It is a research demonstration, not an automated customer-service decision system.

| Label | Include | Exclude / boundary |
| --- | --- | --- |
| price_enquiry | Asking the listed price or total item price | Asking for a reduction is bargaining; delivery charges are delivery_enquiry |
| bargaining | Counteroffers, discounts, requests to reduce a price | Neutral price questions |
| availability | Whether an item, size, colour, or quantity is in stock | Asking its material or capabilities |
| product_details | Specifications, dimensions, condition, authenticity, compatibility | Whether that variant is currently available |
| delivery_enquiry | Coverage, cost, pickup, or timing before an identified dispatch | Locating an existing dispatched order |
| purchase_intent | Explicit instruction to buy, reserve, or place an order | Mere interest, availability questions, and payment methods alone |
| payment_enquiry | Payment methods, account details, instalments, payment confirmation | Requests to return funds |
| order_tracking | Status/location of an existing order or dispatch | General delivery policy |
| cancellation | Stop an order or remove an item before fulfilment | Explicit return-of-funds requests |
| refund_request | Return funds, including after a return or failed fulfilment | Cancellation without a request for money back |
| needs_context | A fragment, reference, or response whose intent cannot be resolved | An explicit intent despite informal grammar or spelling |
| out_of_scope | Unrelated conversation, greetings alone, seller solicitation | A buyer intent mixed with a greeting |

## Ambiguity and multiple intents

Annotate every explicit commerce intent in `labels`, sorted lexicographically. A record with multiple commerce labels belongs to the `challenge` split in this pilot. Do not pick an arbitrary primary intent. The single-label model is evaluated on those records separately for top-one membership only; that score does not measure complete multi-intent detection. `needs_context` and `out_of_scope` are exclusive routing labels and cannot be combined with any other label. A greeting followed by a price question is price_enquiry. A cancellation plus a refund request gets both labels. Do not infer purchase_intent from asking for bank details alone.

When a plausible alternative label exists, record it in `annotation_note` and ask a reviewer to adjudicate. Treat conditional or hypothetical purchases cautiously. Negated intent is not positive evidence: "I am not cancelling; where is my parcel?" is order_tracking. Language variety is an AI-proposed description, not an ethnic, geographic, or personal attribute.

## Human review procedure

Review text for naturalness, semantic equivalence within each scenario, labels, unsafe or private content, and language-variety claims. A fluent reviewer should independently label a shuffled export without seeing proposed labels, then adjudicate disagreements. Record reviewer identifier, date, changed labels, rationale, and the exact reviewed data version in a separate review log. Only actual signed-off records may change review_status. Automated validators and AI checks do not count as human review. No agreement statistic is available until independent annotation happens.

## Illustrative boundaries

- "How much is the blender?" → price_enquiry.
- "You fit remove 2k?" → bargaining.
- "Send account" → payment_enquiry.
- "I want two, send account" → payment_enquiry + purchase_intent.
- "That one" → needs_context.
- "Cancel am and return my money" → cancellation + refund_request.

Examples in this guide are not held-out evaluation data. Related dataset messages may share these linguistic patterns, which limits independence.
