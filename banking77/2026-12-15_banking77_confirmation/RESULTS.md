# When does probability protection change intent routing?

**BANKING77 official-test confirmation for the Neural Networks manuscript**

After 12 of 16 recent feedback requests concerned the family under adaptation, posterior-dependent protection reduced the rate at which the router sent other requests into that family. The separately tuned policy prevented **6.55 misroutes per 1,000 outside-family evaluations** relative to ordinary Bayesian mixing (95% paired interval 4.78 to 8.42). The estimate met the prespecified practical target of five, although the interval includes benefits below five. Holding specialist strength constant isolated a smaller effect of the floor itself, **2.54 fewer misroutes per 1,000** (1.47 to 3.70). Of the 21 cross-family errors it prevented at matched strength, 17 became predictions of the exact intent. It introduced no cross-family errors in this comparison.

## Primary workload

The official test CSV contained 3,080 rows. Seven matched a normalised training query and one repeated a same-label test query. The 3,072 eligible requests were each evaluated under three separately adapted families. This yielded 8,376 outside-family and 840 in-family evaluations, or 9,216 decisions per method and workload. A cross-family misroute occurs when the correct intent lies outside the adapted family and the predicted intent belongs to it. Each family receives equal weight when computing rates and accuracy differences.

| Dynamic versus ordinary mixing | Separately tuned | Matched strength |
|---|---:|---:|
| Ordinary → dynamic cross-family errors, out of 8,376 | 266 → 211 | 232 → 211 |
| Prevented / introduced errors | 56 / 1 | 21 / 0 |
| Distinct outside queries switching across the boundary | 55 | 21 |
| Prevented errors that recovered the exact intent | 46 / 56 | 17 / 21 |
| Introduced errors that displaced an exactly correct intent | 0 of 1 | No introduced errors |
| Fewer errors per 1,000 outside evaluations (95% interval) | 6.55 (4.78 to 8.42) | 2.54 (1.47 to 3.70) |
| Change in exact in-family accuracy, percentage points (95% interval) | −0.14 (−0.45 to 0.00) | 0.00 (0.00 to 0.00) |
| Families with fewer cross-family errors | 3 / 3 | 2 / 3 |

The separately tuned policy met all five locked criteria, including a lower confidence bound above −1 percentage point for adapted-intent accuracy. The matched-strength reduction also met its sequential criterion of a positive lower bound. Its magnitude fell below the five-per-1,000 policy target. The two comparisons differ only in the strength of the ordinary card-payment specialist, which had selected 0.5 in development compared with 0.25 for both protected methods. The ordinary and dynamic card-payment policies made identical cross-boundary decisions on outside queries at the common strength.

| Adapted family | Outside / inside evaluations | Separately tuned errors, ordinary → dynamic | Matched-strength errors, ordinary → dynamic | Matched net reduction per 1,000 |
|---|---:|---:|---:|---:|
| Card payments | 2,832 / 240 | 92 → 58 | 58 → 58 | 0.00 |
| Cash withdrawals | 2,832 / 240 | 102 → 95 | 102 → 95 | 2.47 |
| Transfers | 2,712 / 360 | 72 → 58 | 72 → 58 | 5.16 |

## Choosing an operating point

Both protected policies met the same half-reference probability floor in all 9,216 primary probe evaluations. The fixed floor made fewer cross-family errors. The posterior-dependent rule intervened less often and retained more of the adapted intents' exact accuracy. Relative to the fixed floor, the dynamic rule incurred 5.38 additional misroutes per 1,000 outside evaluations (descriptive 95% interval 3.93 to 7.03) and gained 0.65 percentage points on adapted intents (0.09 to 1.34). The frozen classifier achieved the highest overall accuracy on the eligible benchmark mix and the lowest accuracy on the adapted intents.

| Separately tuned primary condition | Outside-to-adapted errors / 8,376 | In-family exact accuracy, equal-family mean | Overall exact accuracy / 9,216 | Probe projections | Issued floor breaches / 9,216 |
|---|---:|---:|---:|---:|---:|
| Frozen reference | 83 | 88.15% | 8,319 (90.27%) | 0 | 0 |
| Ordinary mixing | 266 | 90.88% | 8,212 (89.11%) | 0 | 365 |
| Fixed floor | 166 | 90.09% | 8,284 (89.89%) | 1,239 | 0 |
| Posterior-dependent floor | 211 | 90.74% | 8,257 (89.59%) | 638 | 0 |

## Dependence on recent feedback

| Simulated feedback history | Separately tuned, fewer misroutes per 1,000 (95% interval) | Matched strength, fewer misroutes per 1,000 (95% interval) |
|---|---:|---:|
| Sampled in the training history pool's intent proportions | 0.24 (−0.23 to 0.71) | 0.12 (0.00 to 0.36) |
| 12 of 16 requests from the adapted family, primary | 6.55 (4.78 to 8.42) | 2.54 (1.47 to 3.70) |
| 16 of 16 requests from the adapted family | 11.16 (8.98 to 13.53) | 3.87 (2.58 to 5.29) |

Throughout, we resampled each eligible query jointly across families and methods in 5,000 paired bootstrap replicates. The intervals condition on the frozen heads, the three chosen families and the simulated histories. The experiment measures top-1 intent routing. Customer resolution times, actual service arrivals and the frequency of concentrated traffic in deployment remain unmeasured.

## Implication for the paper

The held-out routing result complements the earlier greedy identifier-completion result. After a burst of specialised feedback, preserving probability on other intents can change the router's first choice and recover the exact class. Under the training-pool traffic mix, that decision benefit was small and uncertain. The separately tuned comparison estimates the effect of deploying the whole policy. The matched-strength comparison gives the appropriate estimate for attributing a routing benefit specifically to protection.

## Provenance

The protocol, code, frozen assets and all 576 training-only feedback histories were locked before the first official test request. The [lock](LOCK.json) records 17:09:47 UTC on 14 December 2026; the [source receipt](inputs/retrieval.json) records the first request at 17:10:08 UTC. Both correspond to 15 December in Seoul. No test label entered a feedback history, fit or tuning decision. See the [protocol](PROTOCOL.md), [complete paired results](results/paired_summary.csv), [verification](results/verification.json) and [reproduction instructions](README.md).

