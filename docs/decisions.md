# Decision Records

## DR-001
Context: cancellation data are highly imbalanced.
Decision: use PR-AUC and an OOF cost threshold rather than accuracy.
Consequence: threshold can reduce false negatives but increase false positives.

## DR-002
Context: refund and delivery-time fields leak outcomes.
Decision: exclude both from operational cancellation models.
Consequence: lower optimistic leakage but lower apparent test discrimination.

## DR-003
Context: the support assistant can hallucinate unsupported answers.
Decision: use cosine similarity refusal, output masking and input guardrails.
Consequence: some valid low-similarity questions are refused.

## Risk register
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Model drift | medium | medium | PSI/KS monitoring and retraining gate |
| Data privacy | low | high | no raw prediction identifiers; pseudonymisation not required |
| Fairness disparity | medium | medium | city monitoring and human review |
| Hallucinated support answer | medium | high | grounding threshold and exact refusal |
