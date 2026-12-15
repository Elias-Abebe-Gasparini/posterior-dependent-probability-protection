# BANKING77 development pilot

## Question and decision rule

After a concentrated period of customer-service traffic, does a floor of 0.5 on established intents prevent wrong routes into the adapted family? The primary contrast is ordinary minus dynamic wrong-route rate per 1,000 outside-family probes. The fixed floor answers whether the dynamic design adds anything to static protection. This is a simulated service workload on labelled benchmark queries. A correct customer-service resolution, end-to-end deployment cost and natural traffic frequencies are outside the measurement.

Proceed to designing an untouched confirmation only if the primary workload satisfies all of the following development criteria.

- At least 10 distinct outside-family queries switch into or out of the adapted family between ordinary and dynamic routing across the three family experiments.
- The average reduction is at least 5 wrong routes per 1,000 outside-family probes, with a positive reduction in at least two of the three families.
- Mean accuracy on adapted intents falls by at most 1 percentage point relative to ordinary mixing.

These are prospective practical thresholds for this pilot. Report paired uncertainty, frozen and fixed comparisons and the operating conditions regardless of the gate. The gate does not authorise opening the official test split.

## Inputs and split

Use only the original PolyAI BANKING77 training CSV, pinned by SHA-256 in inputs/source.json. Read the label from category and use the exact original wording for the encoder. Collapse exact matches after Unicode NFKC, case folding and whitespace normalisation, checking that duplicate labels agree. Within each of the 77 labels order the deduplicated IDs by a seeded SHA-256 digest and partition at cumulative 40%, 60%, 70% and 80% (floored). The five disjoint sets train the reference, fit the specialist, tune models, supply synthetic feedback histories and assess development outcomes, respectively. All 77 labels are known to the frozen classifier. The official test file is never requested or opened.

## Model and methods

Use a frozen, pinned all-MiniLM-L6-v2 sentence encoder with mask-mean pooling, L2 normalisation and a maximum of 128 tokens. Train a 77-way ridge-regularised softmax reference head on the reference set (mean cross-entropy, penalty 0.0001 times half the squared coefficient norm, including the intercept). Select its temperature by validation log loss from 0.6, 0.8, 1, 1.25, 1.5. Separately fit a low-rank residual with an intercept on the specialist training subset for each family, changing only that family's output logits. Rank is at most 8, Adam learning rate 0.03, fixed 120 full-batch updates, weight penalty 0.0001 per factor, seed 7715 plus family index. No model selection uses development-probe labels.

Use three prespecified operational families derived from training-label names, with disjoint label sets. Card payments comprise all names containing card_payment. Cash withdrawals comprise all names containing cash_withdrawal plus wrong_amount_of_cash_received. Transfers comprise all names containing transfer except top_up labels. Report the resulting lists. For each family all remaining labels are outside its adaptation support.

Compare frozen, ordinary hierarchical mixing, fixed-floor hierarchical mixing and posterior-dependent hierarchical mixing. Both floor methods use rho = 0.5. For each nonfrozen method separately select residual amplitude from 0, 0.25, 0.5, 1 by the complete issued validation log loss on the primary workload, weighted 75% inside and 25% outside. Ties resolve to the smaller amplitude. Apply the chosen amplitude in all workloads. As a secondary controlled comparison evaluate all methods at the dynamic method's chosen amplitude. Use double-precision predictive distributions. Score top-1 over all 77 labels. Check equivalence with the manuscript's released scalar replay, distribution normalisation, conditional invariance and issued outside floors.

## Workloads and evaluation

Each simulated shift starts with both mixture weights at one half. Play two eight-request feedback passages, resetting the local weight before the ninth request and carrying the persistent weight across the reset. Score the next probe with the weights following request 16, before any new reset and before seeing the probe label. Thus the second passage contains eight feedback requests and a ninth decision. Primary histories contain six inside and two outside requests per feedback block in random order. Two secondary workloads use randomly sampled natural-mix training histories and exclusively inside-family histories. These are service simulations, not observed chronological streams.

Generate 64 independent histories per family and workload from the dedicated feedback pool, sampling without replacement within a shift, with separate deterministic seeds for validation and development histories. Assign each probe to one history by a deterministic hash of its query ID and the evaluation salt, blind to its class. Reuse identical histories/probes for all policies. Report rescues and inflicted errors (outside to inside), ordinary errors, net per 1,000 outside queries, inside-family accuracy, all-probe accuracy on the unweighted development mix, corrections, outside-floor breaches and predicted-route changes. Report the three fixed families separately and their equal-weight mean. Report a paired 95% percentile bootstrap over unique query IDs shared across families (2,000 replicates), conditional on these heads, families and simulated histories. Do not treat repeated evaluation of the same request as independent. Separate the stronger stress and natural-history results from the primary contrast.
