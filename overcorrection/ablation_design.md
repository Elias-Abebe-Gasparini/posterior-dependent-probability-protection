# Own-history ablation at the published floor

This is an exploratory analysis of the previously scored aligned panel. It was specified after examining the aggregate counts and the one-step effects on the dynamic and fixed histories, and before calculating the intermediate policy's outcomes.

The intermediate policy starts from the fixed rule. At the current passage-local weight, it tests the *uncorrected local mixture's* outside ratio. If it already meets the floor, the fitted specialist is used unchanged. Otherwise, the policy applies the original fixed specialist floor in full. Its own issued probabilities determine subsequent local and stream weights. Neither the observed target nor the outer weight decides whether to skip. Token outcomes are used after the decision for scoring and updating.

Use the same twelve heads, document order, local reset, persistent outer weight, floor 0.5 and causal voting order as the confirmed comparison. All 196,608 position evaluations enter each policy. Contrast fixed minus intermediate, then intermediate minus dynamic, in nats per token. The two signed contrasts add to fixed minus dynamic; other intermediate policies would give other decompositions. A positive difference favours the second policy.

For intervals, use the 20,000 public paired within-corpus cluster-count replicates conditional on the fitted draws. Accumulate the complete-passage log-likelihood ratios for each arm and then evaluate the persistent mixture anew for every resample. Use joint resamples for the two policy differences. Corpus and model summaries are descriptive. These are intervals for an exploratory contrast on the original observations, not a new confirmation.
