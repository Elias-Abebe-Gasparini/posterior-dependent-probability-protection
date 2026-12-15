# When does the dynamic floor improve exact routing?

This is a retrospective standardisation of the official BANKING77 matched-strength predictions. The input file SHA-256 is a1d12248f8ba06e1e0c2841f0612eb901465c899cf7474207170693835258f8d. The 3,072 eligible requests each enter three scenarios. The feedback history is held fixed at 12 of 16 requests from the adapted family for the main contrast. The variable x is the hypothetical share of *subsequent* in-family requests. No new histories, predictions or test cases are generated.

For exact accuracy the pooled dynamic-minus-fixed difference is

    D(x) = x (756 - 751)/840 + (1 - x) (7501 - 7533)/8376.

There are five additional exact in-family successes and 32 fewer exact outside successes. At the observed evaluation mix, dynamic thus gives 8,257 correct vs 8,284 for fixed and 8,319 for the frozen reference out of 9,216. The dynamic floor improves on ordinary mixing (8,240). The estimated zero of D is 0.390925. This exploratory crossing is specific to the pooled case mix within each stratum. It is neither a decision rule nor a validated traffic threshold. The original 9.1% reduction concerns a different endpoint and comparator, namely outside-to-adapted misroutes versus ordinary mixing (232 to 211).

| In-family share | Dynamic minus fixed, percentage points | Paired 95% interval |
|---|---:|---:|
| 10% | -0.284 | [-0.424, -0.154] |
| 25% | -0.138 | [-0.314, +0.054] |
| 50% | +0.107 | [-0.185, +0.444] |
| 75% | +0.351 | [-0.087, +0.849] |
| 100% | +0.595 | [+0.000, +1.256] |

The 5,000 percentile resamples draw whole request IDs jointly across all three families and policies (seed 952072). These are pointwise intervals conditional on the fitted heads and histories. The same seed gives corresponding resamples for secondary feedback conditions. No threshold interval is reported because some resamples have no interior crossing. The family-weighted primary BANKING77 outcome remains unchanged. Reweighting assumes case mix within each stratum remains fixed and cannot establish performance under a change in chronological feedback.

Run python operating.py in this folder, or supply the path to the public paired_predictions.csv.gz as the first argument. NumPy is required. The csv files include all three feedback conditions and comparisons against ordinary, fixed and frozen predictions.
