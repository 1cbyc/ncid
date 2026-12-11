# First review: 24 training messages

Prepared for [Isaac Emmanuel](https://nsisong.com) of [Nsisong Labs](https://nsisonglabs.com).

This starter batch has one scenario pair per label, selected only from the training split. All labels and language-variety assignments below are AI proposals. No item has human sign-off. This is a guided owner review, not blinded independent annotation.

## What to do now

1. Open the local `review-work/starter-v0.1/review.csv`, or reply in chat using the row numbers below.
2. For each row, say **keep**, or supply more natural wording and/or corrected labels. You can mark **unsure**. Do not force a label when context is missing.
3. Note whether the language sounds natural to you. If another fluent reviewer is needed for a variety, say so.
4. Give an explicit sign-off only for the rows you actually reviewed. Blank fields are not approval.

Suggested reply: `Row 3: change wording to “…”; label availability; sounds natural.` The CSV includes corrected_text, corrected_labels, naturalness, reviewer_notes, reviewer_id, and review_date columns. Proposed labels remain visible, so this review cannot be used to calculate blind inter-annotator agreement.

Feedback will be preserved against the v0.1 hash and incorporated into a new training-data version. The v0.1 test and published measurements must remain unchanged. Future model tuning uses validation, with a fresh independently reviewed test set needed for stronger claims.

| Row | Proposed label | Proposed variety | Message |
| --- | --- | --- | --- |
| 1 | price_enquiry | en-NG | What is the price of this Ankara fabric per yard? |
| 2 | price_enquiry | pcm | How much una dey sell this Ankara for one yard? |
| 3 | bargaining | en-NG | Can you take eighteen thousand instead of twenty? |
| 4 | bargaining | pcm | Make I pay eighteen thousand instead of twenty, you gree? |
| 5 | availability | en-NG | Is the red blender currently in stock? |
| 6 | availability | pcm | That red blender dey ground now? |
| 7 | product_details | en-NG | Is this wristwatch water resistant? |
| 8 | product_details | pcm | Water fit touch this wristwatch without spoiling am? |
| 9 | delivery_enquiry | en-NG | How much is shipping to Uyo? |
| 10 | delivery_enquiry | pcm | To send am reach Uyo go cost how much? |
| 11 | purchase_intent | en-NG | I have decided to buy the standing fan. |
| 12 | purchase_intent | pcm | I don decide, na that standing fan I go buy. |
| 13 | payment_enquiry | en-NG | Send the account number I should transfer to. |
| 14 | payment_enquiry | pcm | Send account wey I go transfer the money put. |
| 15 | order_tracking | en-NG | Where is the parcel you dispatched yesterday? |
| 16 | order_tracking | pcm | That parcel wey you send yesterday don reach where? |
| 17 | cancellation | en-NG | Please cancel my order before it is sent out. |
| 18 | cancellation | pcm | Abeg cancel my order before una send am. |
| 19 | refund_request | en-NG | I paid twice for the same order. Return the extra payment. |
| 20 | refund_request | pcm | I pay two times for one order, return the extra money. |
| 21 | needs_context | en-NG | Is that the one? |
| 22 | needs_context | pcm | Na that one? |
| 23 | out_of_scope | en-NG | Who won yesterday's football match? |
| 24 | out_of_scope | pcm | Who win that ball match yesterday? |
