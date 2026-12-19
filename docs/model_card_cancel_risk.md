# Cancellation-Risk Model Card

## Intended use
Rank order cancellation risk for operational review using order-time features.

## Training data
The original Part A 9,568-row stratified training split. Refund and delivery
completion fields are excluded.

## Metrics
Test ROC-AUC: 0.805942. Test PR-AUC: 0.340691. Test precision:
0.210046. Test recall: 0.585987. Threshold: 0.10.

## Segment metrics
See the five-city fairness table in reports/partE_serving_and_responsible_ai.md.
Demographic parity difference: 0.064127. Equal-opportunity difference:
0.169655. Selection ratio: 0.702065.

## Limitations
Small positive counts in city segments create uncertainty. The model is based
on synthetic data and should not make autonomous account or rider decisions.

## Ethical considerations
Use human oversight, fairness monitoring and no-identifier logging. The model
must not be used to infer protected personal attributes.
