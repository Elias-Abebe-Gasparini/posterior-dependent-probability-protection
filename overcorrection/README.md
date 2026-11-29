# Reproducing the fixed-floor mechanism analysis

The computations start from [release v1.0.0](https://github.com/Elias-Abebe-Gasparini/posterior-dependent-probability-protection/releases/tag/v1.0.0), commit `f449a990f5fc3c024b324cc5f8fcb68b4fe06d20`. The [findings](Mechanism_findings.md) give the primary comparison, costs by target group, and how these vary across models and corpora.

## Run

Use Python 3.13 with NumPy 2.3.1. Run from the repository root and choose a new output directory. The aligned source files in this release are identical to the originals in v1.0.0.

```sh
python -B overcorrection/analyze.py --repository . --output _runs/mechanism
```

The script verifies the archived v1.0.0 manifest digest and all aligned source-file digests within it, retrieves both pre-target weight trajectories using its replay, and separately evaluates the crossed corrections in log space. The script checks all 196,608 predictions from each original arm against their archived losses. It writes the full numerical table and a verification record. `check_skip.py` independently verifies the skip-only policy from an ablation output table when one is supplied as `--ablation-conditions`; the check uses its own scalar trajectory and stream identity.

## Definitions

At the primary floor ρ = 0.50, write u = q(U), r = p(U)/u, w for the local weight and v for the outer weight. The raw local outside ratio is (1−w) + w r. A projection to ratio a retains both within-group specialist conditionals and changes its outside mass to u max(r,a). The fixed threshold is ρ. The dynamic threshold is c(w) = max(0,1−(1−ρ)/w) for w > 0 and c(0) = 0. The threshold concerns the local mixture, which supplies the passage account. The outer mixture can sometimes furnish additional protection of its own.

The pre-target strata are `neither` for r ≥ ρ, `fixed_only` for c(w) ≤ r < ρ, and `both` for r < c(w). The name `both` allows the fixed projection to be larger than, or equal to, the dynamic projection. Flags use strict numerical comparisons, matching the release; the table also counts differences in corrected specialist ratios exceeding 10⁻¹². No context or target is removed. Six stored group masses rounded to one at positions where neither correction changes the prediction; the code uses the identity without evaluating an indeterminate conditional ratio.

Let L(a;H) denote the realised negative log probability from a one-step rule a at the pre-target weights on the observed history H. F and D denote the fixed and dynamic rules, which each have their own online history, H_F and H_D. At either choice H, the direct cost is L(F;H)−L(D;H). The actual policy cost is L(F;H_F)−L(D;H_D). The history remainder is their difference. For the symmetric decomposition, average direct cost across both histories and separately average the change due to switching histories under F and D. Their sum recovers the actual cost. Position strata are always labelled by the row's chosen history.

The extra specialist mass is u[max(r,ρ)−max(r,c)]. The issued mass difference equals vw times that mass. The excess specialist KL is KL(s_F‖p)−KL(s_D‖p), calculated exactly from the two group masses because both projections preserve the raw within-group conditionals. Its expectation uses the predictor being compared with p, whereas a realised NLL difference scores the observed target.

## Output

Each row of `results/mechanism.csv` selects a scope (all evaluations, corpus, model, model–corpus, or individual fitting cell), comparison history, correction regime, and target group. The row labelled `all` for a grouping is a subtotal; overlapping subtotal rows must not be added together. `positions` counts observations in the row and `scope_positions` counts all evaluations in its scope. Outcome groups partition rows after pre-target classification. Every model–corpus–draw cell has 16,384 positions, so the pooled overall mean equals the paper's equal-cell point estimand. Within a regime or target group, the denominator is the actual number of eligible positions.

Columns ending in `_mean` use the row denominator; an empty numeric field means that the denominator is zero. Columns ending in `_contribution_per_scope_position` divide that row's sum by the full scope denominator. `specialist_cost`, `local_cost` and `issued_cost` all hold the row's two posterior weights fixed. Costs are in nats per token with positive values favouring the dynamic rule. Outside-mass differences are proportions. In particular, 0.01 represents one percentage point. The weight, tolerance and equality-count fields describe pre-target state. No repeated token is treated as an independent replicate to create a confidence interval.

## Full sequence intervention

[Read the two-page analysis](Fixed_floor_overcorrection.pdf). The [own-history ablation](Stream_ablation.md) gives the policy contrasts, paired cluster intervals and commands for reproducing the complete follow-up.
