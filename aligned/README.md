# Aligned holdout and floor sensitivity

This replay compares posterior-dependent protection with a fixed specialist floor at the same required outside-token probability. The primary contrast is **dynamic minus fixed** in mean negative log likelihood (nats per token). A negative value favours dynamic protection. At the locked floor of 0.50 the difference was −0.00056803, with a paired 95% interval of [−0.00072550, −0.00038563] conditional on the fitted draws.

## Reproduce the results

Run the following from the repository root in an environment with Python 3 and NumPy. Choose a new output directory. The script runs locally on a CPU and reads only the distributed arrays.

```sh
python aligned/reproduce.py --output aligned-results
python aligned/verify.py aligned-results
```

The first command replays both policies in passage and token order, recalculates the paired intervals and checks the primary result against the archived per-target losses and all 20,000 pooled conditional bootstrap draws. The second compares each field of the three result tables with the corresponding archived table, then checks that the selected head minimised each policy's own validation objective. Run Python with assertions enabled.

## Design and denominators

The panel comprises 512 SciQ documents and 512 CodeSearchNet Python documents drawn from 512 distinct repositories. Each contributes 32 scored targets per model and fitting draw. GPT-2 small and Pythia-70M-deduped were each evaluated with three fitted draws in each corpus, yielding 12 setting–draw streams, 6,144 passages and 196,608 token evaluations **per procedure**. The two procedures share these observations. All positions enter the primary analysis. In each stream, local weights reset at each passage, whereas the outer weight persists across all passages in their recorded order.

Before confirmation, each procedure selected the head that minimised its own guide loss among 31 candidates for each setting and fitting draw. Both objectives selected the same head in all 12 cases, as documented in the guide scores and head digests. This permits both procedures to start from the same numerical neural predictions while retaining different posterior trajectories. The original author-side protocol fixed the floor at 0.50. The 0.25 and 0.75 replays are later sensitivity analyses with the same fitted heads.

## Input records

Each of the 12 `input/records/predictions/*.npz` files has shape (512 passages, 32 positions) per field. Each file has its own corpus, model and draw. The ordered matrices contain the following scalar observations.

| Field | Definition |
| --- | --- |
| `q` | Frozen reference negative log probability of the revealed target, in nats |
| `p` | Unprotected specialist negative log probability of the same target, in nats |
| `u` | Frozen mass on the outside set, (q(U)) |
| `r` | Specialist-to-frozen outside-mass ratio, (p(U)/q(U)) |
| `outside` | Boolean membership of the revealed target in the outside set |
| `dynamic_nll`, `fixed_nll` | Originally recorded issued-prediction losses at the locked floor, for validation |

The public `documents.jsonl` maps each ordered passage within its corpus to its anonymous cluster index. SciQ uses documents as clusters and Python uses repositories. `bootstrap_counts.npz` stores the resampling multiplicities: 20,000 draws over the 512 clusters in each corpus and, for the crossed sensitivity, over the three draws within each model–corpus setting. Rebuilding outer-mixture losses uses the account identity on the resampled local accounts. The primary interval holds the fitting draws fixed. `bootstrap_estimates.npz` supplies the original 20,000 pooled conditional estimates at 0.50 as an independent numerical target for the replay.

## Files and scope

- `expected/conditions.csv` records the 72 floor–model–corpus–draw–procedure combinations, including context breaches across all issued distributions and breaches among realised outside targets. Outside ratios and threshold comparisons use the tolerances in the code.
- `expected/setting_draw_differences.csv` gives 36 paired differences. `expected/paired_intervals.csv` gives the pooled, corpus-specific and model-specific conditional and crossed intervals.
- `expected/locked_panel/` contains the original aggregate tables at 0.50, including the interval for each model–corpus pair, per-draw inside and outside loss contributions, and counts of passage-bound breaches. The three all-floor tables above are the direct outputs of the replay command.
- `provenance/guide_scores.csv` records the two guide losses for every candidate. `selected_heads.csv` links each numerical stream to the chosen candidate and original fitted-head digest. The public replay needs the numerical predictions; the fitted-head binaries are unnecessary for these calculations.
- `provenance/original_protocol.md` preserves the author-side protocol, including the historical filenames it used. `lock_summary.json` records its timestamp, primary contrast, bootstrap settings and original protocol digest. `upstream_snapshots.json` identifies the exact public upstream data and model revisions.

These files reproduce the probability projection, causal posterior updates, floor audits and paired analyses from saved scalar observations. Running language models on the original passages or refitting the neural heads is outside this numerical replay. The upstream corpora and model weights remain with their providers. The distributed numerical records omit source text, source code, token IDs and original repository identifiers.
