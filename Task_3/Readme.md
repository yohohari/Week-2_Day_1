# Linear, Ridge, and Lasso Regression Results

| Model | Test RMSE | Number of zero coefficients |
|---|---:|---:|
| LinearRegression | 53.853446 | 0 |
| Ridge (alpha=1.0) | 55.474462 | 0 |
| Lasso (alpha=0.1) | 52.897954 | 3 |

## Five largest LinearRegression coefficients

The list is ordered by absolute coefficient value:

| Feature | Coefficient |
|---|---:|
| s1 | -931.488846 |
| s5 | 736.198859 |
| bmi | 542.428759 |
| s2 | 518.062277 |
| bp | 347.703844 |

## Why Lasso has zero coefficients

Lasso adds an L1 regularisation penalty to the objective. That penalty can set
coefficients exactly to zero when the feature's contribution is insufficient
to outweigh the penalty, effectively removing those features from the model.
At `alpha=0.1`, the `age`, `s2`, and `s4` coefficients are exactly zero.

## Coefficient interpretation

A coefficient is the estimated change in the target for a one-unit increase in that feature, holding the other features constant.
Its sign indicates direction: positive values increase the predicted target and negative values decrease it.
Coefficients for features with different units should not be compared directly; here the diabetes features are standardized, so relative magnitudes are more meaningful.
