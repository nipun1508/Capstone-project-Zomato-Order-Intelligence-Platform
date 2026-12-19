# ETA Model Card

## Intended use
Estimate delivery time for a Zomato-style order at order quote time.

## Training data
The original Part A 9,568-row training split from 12,000 cleaned orders.

## Metrics
Baseline test RMSE: 14.749624 minutes. Selected Lasso test RMSE: 4.917324
minutes. Test MAE: 3.529940 minutes. Test R-squared: 0.888845.

## Segment metrics
City, weather, peak/off-peak and short/medium/long distance results are in
reports/partB_eta_model.md. Missing-distance and extreme-distance segments
require separate monitoring.

## Limitations
The data are synthetic and feature timing may differ from production.

## Ethical considerations
ETA estimates should not be used to penalize riders or infer protected
traits. They should be calibrated and monitored for customer communication.
