# When the fixed specialist floor overcorrects

The fixed specialist floor altered 44,216 of 196,608 predictions on the aligned panel. At the pre-target weights reached by the dynamic learner, **20,681 of those corrections (46.77%) were entirely unnecessary for the local mixture to meet the required floor**. On these positions, imposing the fixed floor raised the issued predictor's negative log likelihood by an average of 0.002971 nats per affected token. The fixed correction transferred an average of **1.699 percentage points** of specialist probability mass to outside types. After both mixtures, the corresponding transfer in the issued distribution averaged **0.515 percentage points**.

The comparison uses the archived floor of 0.50 and all observations from 1,024 documents. Each of the 12 model–corpus–draw streams contains 512 passages of 32 scored targets. All methods use the same selected head in a given stream. A local weight measures the specialist's share before the target is revealed; the persistent outer weight determines the local mixture's share in the issued prediction. The primary one-step comparison changes only the correction, holding both weights at the dynamic learner's pre-target values. Positive loss differences below mean that the fixed floor cost more.

| Local requirement at dynamic pre-target weights | Evaluations | Mean issued cost on these evaluations (nats/token) | Contribution per token across all 196,608 |
|---|---:|---:|---:|
| Neither rule needs a correction | 152,392 | 0 | 0 |
| Only the fixed specialist floor intervenes | 20,681 | +0.002971 | +0.000313 |
| Both rules intervene | 23,535 | +0.001495 | +0.000179 |
| All evaluations | 196,608 | +0.000491 | +0.000491 |

**Who benefits from the transferred mass?** Among the 20,681 fixed-only positions, 18,914 realised targets were inside the adaptation support and 1,767 were outside. The fixed correction cost **0.006512 nats per inside target** but saved **0.034933 nats per outside target** at the issued-prediction level. Their contributions per token across the entire panel were +0.000626 and −0.000314, respectively. The geometric price was also measurable: relative to the raw specialist the extra information divergence averaged 0.009334 nats per affected position. Realised loss depends on which predictor is scored. On these same positions the *specialist alone* gained 0.005470 nats per token under the fixed floor, whereas the *local mixture* lost 0.002985. The issued mixture is the object evaluated in the primary comparison.

**How much of the published difference appears immediately?** The two deployed policies' actual loss difference was **+0.00056803 nats/token** (fixed minus dynamic). Applying both corrections to the dynamic history gave a same-state difference of +0.00049147; the remaining +0.00007656 reflects scoring the fixed policy at its own posterior weights. Using the fixed learner's history instead gave +0.00050979 and +0.00005824. Averaging the two paths allocated +0.00050063 to current correction and +0.00006740 to different posterior states. These are accounting decompositions on the recorded order. The fixed-only positions contribute 63.6% of the direct cost at dynamic weights. The performance of a deployed policy that skips selected corrections also depends on how its subsequent weights evolve.

**Where is the difference largest?** SciQ had more fixed-only corrections (14,662/98,304) than Python (6,019/98,304), yet the per-affected-token cost was smaller on SciQ (+0.001001) than on Python (+0.007770). The model-by-corpus values below pool the three retained fitting draws within each cell. All four cells had 49,152 evaluations.

| Model and corpus | Fixed-only positions | Mean issued cost on affected positions | Contribution per cell token |
|---|---:|---:|---:|
| GPT-2 small / SciQ | 10,652 | +0.000700 | +0.000152 |
| Pythia-70M / SciQ | 4,010 | +0.001800 | +0.000147 |
| GPT-2 small / Python | 3,526 | +0.012794 | +0.000918 |
| Pythia-70M / Python | 2,493 | +0.000664 | +0.000034 |

This is a post-confirmation analysis of the existing sample. It identifies mechanism and heterogeneity within recorded streams; the observed conditional means supply hypotheses for a fresh workload. The original clustered interval concerns the overall policy contrast and does not quantify uncertainty in these new strata.
