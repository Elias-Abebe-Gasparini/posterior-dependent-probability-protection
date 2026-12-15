# Online learning with posterior-dependent probability protection

**Elias Abebe Gasparini · Yonsei University**

This repository contains the numerical evidence for a learner that combines an adapted specialist with a frozen language model. Its online projection accounts for the probability that the reference already supplies to tokens outside the adaptation targets. The experiments compare that rule with a fixed floor under the same protection requirement.

## Reproduce the principal result

From this directory, run the following commands in a Python environment. The aligned replay was tested with Python 3.13 and NumPy 2.3.1. The supporting checks use the Python standard library.

```sh
python -m pip install -r requirements.txt
python aligned/reproduce.py --output aligned-results
python aligned/verify.py aligned-results
python supporting/check_results.py
```

At the prespecified floor of 0.50, dynamic minus fixed loss is −0.000568 nats per token, with a paired 95% interval of [−0.000725, −0.000386]. Each procedure was evaluated at the same 196,608 positions from 1,024 distinct documents. Both met the floor at every evaluated position. The interval conditions on the fitted heads. The [aligned replay guide](aligned/README.md) gives the estimand, sampling units, input fields and floor-sensitivity analyses.

## When the fixed floor overcorrects

The fixed floor intervened at 44,216 positions. At 20,681 of these, the local mixture on the dynamic trajectory already satisfied the required floor. A policy that skips wholly unnecessary corrections and updates its own weights recovered 65.1% of the fixed-to-dynamic loss improvement in a retrospective analysis of the same panel. The policy saved 0.000370 nats per token versus the fixed floor (paired conditional 95% interval [0.000202, 0.000508]). [Two-page analysis](overcorrection/Fixed_floor_overcorrection.pdf) · [Code, results and instructions](overcorrection/README.md)

## When protection changes intent routing

On the official BANKING77 test, after a concentrated feedback history, dynamic protection at matched specialist strength prevented 21 cross-family errors and introduced none over 8,376 outside-family evaluations. Seventeen changes recovered the exact intent. The equal-family reduction was 2.54 errors per 1,000 (95% paired interval 1.47 to 3.70). The separately tuned policy comparison also reflects a difference in card-payment specialist strength. [Routing results, design and reproduction instructions](banking77/README.md)

## The cost of restricting the correction

[Theorem 2 and its proof](extension/01_theory/PROOF.md) give the sharp worst-case excess specialist divergence at a fixed context. If a rule must meet the local floor for every posterior weight and may return at most K distinct corrected distributions, its optimal worst-case excess is B/K. B is the divergence of the fixed projection. The statement concerns the cost of changing the specialist distribution. A smaller change need not improve classification.

## When the two protected rules differ

At matched specialist strength, following 12 in-domain labels among 16 feedback requests, protection reduced outside-to-adapted misroutes relative to ordinary mixing by **9.1% on BANKING77** (232 to 211) and **10.9% on CLINC150** (1,061 to 945). On CLINC150 the latter reduction amounts to 0.955 per 1,000 outside evaluations (95% paired interval 0.774 to 1.145). It diminished to 0.016 per 1,000 under feedback drawn from the training pool.

The solid marker shows the prespecified CLINC150 comparison with the equally protected fixed rule. The posterior-dependent rule led by 0.110 percentage points in exact accuracy at a 75% in-domain share of subsequent requests (95% paired interval 0.043 to 0.183). At the benchmark share of 10%, the fixed rule led by 0.106 points and the frozen classifier had the highest accuracy. These are standardised comparisons under simulated feedback. Each query is resampled jointly across its associated domains and fits.

![Difference in exact accuracy between posterior-dependent and fixed protection by in-domain share on BANKING77 and CLINC150. The fixed rule leads at low shares and the posterior-dependent rule at high shares.](extension/figures/traffic_comparison.png)

[Study materials and instructions](extension/README.md) · [BANKING77 traffic analysis](extension/02_banking77/RESULTS.md) · [CLINC150 protocol](extension/03_clinc150/PROTOCOL.md) · [Results](extension/03_clinc150/official/decision.json)

Run `python -B extension/verify.py` from the repository root to verify the checksums, test the proof numerically and regenerate the routing comparisons. Add `--predict` to recompute CLINC150 predictions from the fitted heads and saved embeddings. These checks require no downloads after installing the dependencies.

## Supporting analyses

| Files in `supporting/` | What can be checked |
|---|---|
| `identifier_scores.csv` | Correctness and first-subtoken losses per site and fitting setting, with anonymous site and repository indices. The four settings share 3,263 sites in 42 repositories. Of 13,052 site–setting pairs, 3,151 have a first target outside the adaptation support. |
| `saturation_pilot.csv`, `saturation_intervention.csv` | Predicted and observed crossing times for each eligible example and setting, plus event indicators. The observation horizon is 160 updates. A restricted time of 161 denotes censoring for an observed outcome or a forecast beyond the horizon for a prediction. |
| `saturation_denominators.csv`, `saturation_first_step_*.csv` | Archived denominators and run-averaged errors and contrasts. The checking script recalculates pilot errors, event counts, and intervention errors for the logit, output and integrated-output forecasts across the three sample restrictions. |
| `historical_conditions.csv`, `historical_paired_intervals.csv` | Earlier replay results per condition and archived paired intervals. The script sums condition-level breach counts and checks the reported matched-floor estimate. The historical bootstrap intervals are provided as aggregate results. |
| `timing_summary.csv`, `timing_contrasts.csv` | Observed decoder performance on the original hardware, summarised across measured windows. |

On the identifier panel, three adaptive predictors were each correct on the same 2,948 site–setting pairs. Comparing the ordinary and protected predictions on all 3,151 outside first subtokens gives 82 and zero floor breaches respectively. The correctness indicators and observed losses permit both checks independently of the target names.

## Sources and scope

The [CLINC150 materials](extension/03_clinc150/README.md) include source attribution, the original local protocol lock, numerical records and refitting instructions. The two UCI datasets underpin the geometric diagnostic. The frozen language models and original language corpora can be obtained from their providers. The exact revisions used for the language experiments are in [the upstream revision list](supporting/upstream_revisions.json). Upstream pretrained weights, original request and corpus text, tokenised windows, source code examples, generated identifiers, and the author's private archive are excluded from this distribution. The BANKING77 folder supplies the fitted routing heads, representations and training-only history assignments for a causal replay. In the language-model experiments, replay starts from recorded probabilities or outcomes. An independent refit would also require obtaining the upstream assets, recreating the feature extraction and rerunning model fitting.

The original sources retain their respective terms. In particular, CodeSearchNet documents separate licences for the repositories contributing its code samples. SciQ carries a non-commercial licence and the AG News card identifies research-use restrictions. See the [CodeSearchNet licence notes](https://github.com/github/CodeSearchNet#licenses), [SciQ dataset card](https://huggingface.co/datasets/allenai/sciq), [AG News dataset card](https://huggingface.co/datasets/fancyzhx/ag_news), [UCI optical digits](https://doi.org/10.24432/C50P49) and [UCI diagnostic breast cancer](https://doi.org/10.24432/C5DW2B).

## Licensing and citation

The original code and accompanying software documentation are released under the [MIT licence](LICENSE). Original derived numerical data are released under [CC BY 4.0](LICENSE-DATA.md). The upstream sources retain their own terms.

Cite Elias Abebe Gasparini, *Online learning with posterior-dependent probability protection — numerical reproduction materials*, version 1.2.0 (2026). [Versioned release](https://github.com/Elias-Abebe-Gasparini/posterior-dependent-probability-protection/releases/tag/v1.2.0) · [Citation metadata](CITATION.cff)
