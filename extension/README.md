# Posterior information and intent routing

These materials accompany Theorem 2, Appendix A.3 and Supplement Sections S24–S25. The two benchmarks have distinct populations, histories and denominators. Their observations are never pooled.

| Question | Evidence | Reproduction |
|---|---|---|
| What does a limited choice of corrections cost? | [Proof](01_theory/PROOF.md) and [numerical checks](01_theory/checks.json) | 240 constrained optimisations and 300,300 checks of finite sets of corrections. |
| When does a fixed floor help? | [Exploratory BANKING77 comparison](02_banking77/RESULTS.md) | Reweight the same 3,072 queries across three family assignments, retaining all paired decisions. |
| Do the two prespecified effects replicate? | [CLINC150 protocol](03_clinc150/PROTOCOL.md), [first access](03_clinc150/official/access.json), [results](03_clinc150/official/decision.json) | 4,498 eligible requests, ten domains, three fits, six policies, four feedback conditions and two strength comparisons. |

## Offline verification

From the repository root use Python 3.13 and the following commands.

```sh
python -m pip install -r requirements.txt
python -B extension/verify.py
python -B extension/verify.py --predict
```

The extended command includes the shorter check. It evaluates all six policies from saved features, reconstructed history assignments and fitted heads, then compares predictions, interventions, likelihoods and floor ratios with the saved arrays. The shorter command starts from those arrays. Both commands check all files in the release manifest, repeat the numerical theorem checks, read the original BANKING77 decisions and recompute the CLINC150 tables and 5,000 paired resamples in a temporary directory. They leave the source files untouched. An optional [source verification procedure](03_clinc150/README.md) checks all 19 files from the original protocol lock.

[Figure S4](figures/traffic_comparison.pdf) plots exact accuracy under posterior-dependent minus fixed protection. Each point refers to a different share of *subsequent* in-domain requests. The preceding feedback remains fixed. To redraw it, install Matplotlib and run `python -B extension/figures/plot_mix.py` in a separate copy. The script writes the PDF and PNG in the figures directory. Rendering metadata can differ across systems.

The 39.1% and 41.9% point crossings describe these two specific sets of predictions. Only the CLINC150 comparison at 75% was a prespecified test of the accuracy difference. The BANKING77 interval at 75% includes zero. A reduction in misroutes relative to ordinary mixing and a change in exact accuracy relative to the fixed floor answer different questions.

## Exact ties in the crossover diagnostic

The original [descriptive counts](03_clinc150/official/crossings.csv) compare separately computed floating-point accuracies. Their subtraction can give an exact tie a small positive or negative sign, depending on the numerical libraries. For comparisons across machines, use [the exact count table](exact_crossings.csv). It uses the same 5,000 resamples and counts a crossing only when the two integer differences in correct decisions have strictly opposite signs. A zero at either endpoint is recorded separately. The verifier checks the exact counts, the original file hashes and whether the floating-point counts are consistent with the number of ties. Neither ordered test uses the crossover count.
