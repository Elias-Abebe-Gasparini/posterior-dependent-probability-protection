# Cost of retaining a fixed correction that the mixture can already afford to skip

The paired comparison on the original 1,024 documents gives a fixed-minus-dynamic difference of 0.00056803 nats/token. When a fixed-floor policy skips a correction exactly when its current raw local mixture already meets the floor, its loss falls by **0.00036967 nats/token**, with a paired conditional 95% interval of **[0.00020243, 0.00050752]**. Allowing the remaining necessary corrections to be just large enough saves another **0.00019836** **[0.00014585, 0.00024918]**. Those two differences add to the published point estimate; the interval endpoints are calculated for each contrast using the same resamples.

Skipping wholly redundant corrections recovered **65.1%** of the observed fixed-to-dynamic improvement along this intermediate-policy comparison. This percentage uses the point estimates. Each policy learned both of its own posterior weights. The 20,681-position count elsewhere in the analysis is defined by the original dynamic trajectory; the number of projection events changes when the policy generates a different trajectory. Fixed, skip-when-covered and fully dynamic policies projected 44,216, 23,536 and 23,535 times respectively.

The three policies each had 0/196,608 context breaches and 0/6,144 passage-bound breaches. There were no excluded positions. Cluster resampling uses all 20,000 original paired draws, whole SciQ documents and Python repositories, with the complete stream likelihood recomputed from its two accounts. The interval is conditional on the twelve fitted heads. The proposed policy was evaluated retrospectively on the same panel as the confirmation. The corpus and model breakdowns are descriptive.

On Python, skipping wholly redundant corrections saved 0.00054606 nats/token, and sizing the remaining corrections saved 0.00034870. The corresponding SciQ estimates were 0.00019328 and 0.00004802, with the latter interval spanning zero. An actual-coder benchmark or improved task accuracy would require a separate evaluation.

## Reproduction

From the repository root in this release:

```sh
python -B overcorrection/analyze.py --repository . --output _runs/mechanism
python -B overcorrection/reference_share.py --analysis overcorrection/analyze.py --repository . --output _runs/reference-share.json
python -B overcorrection/skip_ablation.py --aligned aligned --output _runs/ablation
python -B overcorrection/check_skip.py --repository . --ablation-conditions _runs/ablation/ablation_conditions.csv
python -B overcorrection/independent_check.py aligned/input/records/predictions _runs/cross-check
```

Use NumPy 2.3.1 and Python 3.13. The outputs in `results/` contain the descriptive scores, full conditions and intervals, and verification summaries from independent calculations. The input files and original head selection are part of [release v1.0.0](https://github.com/Elias-Abebe-Gasparini/posterior-dependent-probability-protection/releases/tag/v1.0.0). The additional comparisons in this release are retrospective. Codex assisted with its design, implementation and analysis in this research session.
