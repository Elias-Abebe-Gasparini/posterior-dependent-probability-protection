# CLINC150 prospective confirmation

Version 1. This local specification is fixed before acquisition of the official test parquet. Its SHA-256 manifest also covers the source code, domain map, training and validation inputs, fitted heads, calibration, selected amplitudes, history arrays and assignment rules. A local time-stamped lock is not an external preregistration. BANKING77 is exploratory motivation and is never pooled with CLINC150.

## Question and scope

With fixed neural features and 150 in-scope labels, does posterior-dependent protection prevent outside requests from being routed into an adapted domain after concentrated feedback? Does it improve exact accuracy relative to the equally protected fixed rule when the next requests predominantly come from that domain? CLINC150 is a replication across intent domains under simulated feedback. It does not measure customer outcomes or a chronological service.

Source: Larson et al. (2019), https://aclanthology.org/D19-1131/ . Use only clinc/clinc_oos plus, revision 155b9c710419136e17307b80d0a13e68cd46b4ec, split-specific parquet files. Exclude the explicit oos class because it lacks an in-scope intent. Evaluate all ten groups in the authors' domains.json, Git blob 60a74358e52060e60b6128ae4efe679e9d6ba69c, each with 15 intents. The outside set for each scenario comprises the other 135 intents. Apply Unicode NFKC, case folding and whitespace collapse, then SHA-256 for identity. Remove test matches to the in-scope train or validation rows, drop all rows of any internally conflicting duplicate, and retain the first same-label duplicate only. Report eligibility counts and every domain. Do not select or refit on test results.

## Training and policies

Freeze all-MiniLM-L6-v2 at c9745ed1d9f207416be6d2e6f8de32d1f16199bf, masked mean, L2 normalisation, 128 tokens and an intercept. For each of 15001, 15002, 15003, randomly partition training examples within intent 60/20/20 for reference, specialist and feedback. Fit a 150-class reference by penalised multinomial likelihood, penalty coefficient 0.0001 on half squared norm. Calibrate on in-scope validation by log loss over temperatures 0.6, 0.8, 1, 1.25, 1.5. Fit a rank-eight residual on domain labels using the adaptation partition and 120 full Adam steps at 0.03. Frozen and unprotected ordinary mixing are controls. Fixed and local posterior-dependent correction at rho=0.5 use the same reference and fitted residual. Two additional comparators are included.

* A capped local weight min(w,0.5/(1-r)) for r<1, with unmodified expert likelihood updates of the latent odds and outer updates using the capped mixture. For r>=1 the original weight is used. It offers pointwise protection only in this comparison.
* A correction crediting the outer reference as well, applying c(vw) to the specialist. This protects the issued distribution without requiring protection of the inner mixture.

Select each nonfrozen policy's logit multiplier independently from 0, 0.25, 0.5, 1 by the validation average of 0.75 times mean in-domain NLL plus 0.25 times mean outside NLL after a separate concentrated validation history. Break ties at 12 decimals by smaller amplitude. Retain zero choices. The primary matched comparison uses the local dynamic choice for every nonfrozen predictor within each seed and domain. Report independently tuned comparisons as secondary. All policies update from identical revealed labels using their own histories of predictions. No official query enters any posterior.

## Streams and operating conditions

For each domain, seed and history condition generate 64 training-only histories of two eight-label blocks without replacement within a history, with local reset at the ninth label. Both weights start at 0.5 and only the outer weight persists across blocks. Draw 6 of 8 labels from the domain in each primary block, 4 of 8 or 8 of 8 for sensitivity, or sample the whole feedback pool uniformly (natural). Precompute all histories before access. Choose the history for a probe by the first 12 hex digits of SHA-256 of clinc:official:seed:domain:condition:normalised-query-hash modulo 64, where the final component is the query identity digest. Score top-1 after the sixteenth observed label. Use the first sorted label for ties.

The subsequent in-domain prevalence x is a separate standardisation variable. Exact accuracy is x times pooled in-domain exact accuracy plus (1-x) times pooled outside exact accuracy, evaluated at x=0, 0.1, 0.25, 0.5, 0.75 and 1. The 75% value reflects continued concentration. It is not inferred from the benchmark label distribution. Each eligible query contributes once inside and nine times outside per fit. Preserve all three seeds and every domain as paired repeated measures. The observed-mix accuracy is at x=0.1. No pooled BANKING77 estimate is used to choose a cut point on CLINC150.

## Confirmatory decision and inference

Two fixed-sequence tests on the primary history and matched strength. Use 5,000 paired percentile bootstrap resamples of unique eligible query IDs, retaining all predictions across methods, seeds and domains for each ID. Seed 150770. Take the 2.5th and 97.5th percentiles. Inference is conditional on the three fixed fits, ten domains and simulated histories.

1. For each outside-domain evaluation, count any top-1 prediction in the adapted domain as a misroute. Test the pooled ordinary minus dynamic difference per 1,000 such evaluations. Replication requires the lower bound above zero. Record absolute counts in both directions, exact recoveries, in-domain changes and the number of domains improving. A relative reduction is undefined if the baseline count is zero.
2. Only upon passing (1), test dynamic minus fixed exact accuracy at x=0.75 in percentage points. A lower bound above zero supports an accuracy advantage. Report the estimate and interval regardless. Do not declare both claims confirmed if either test fails.

For a crossover, require opposite signs at the two endpoints and an interior root of the linear accuracy difference. Report its descriptive value and how many bootstrap samples have an interior root. Do not condition intervals on successful crossings. The exploratory BANKING77 value of 39.1% is not a predicted universal threshold. Other workloads, standardisations, individual seeds and domains, baseline comparisons, independently tuned results, NLL, floor audits and coverage are descriptive. No searching for a winning subset. Report a null or adverse result explicitly. A change in the history does not represent a change in x.

## Integrity

Before any test access, run a training/validation-only code check, seal with seal.py and verify LOCK.sha256. The test reader validates the lock and records the access time before retrieving the separate test file. Verify simplex sums, the common outside conditional, the issued floor for each protected policy within 1e-10, and independently recompute sampled predictions using probability-space updates. Preserve inputs, selection tables, per-query decisions, paired comparisons, bootstrap and checksums. If a technical repair is required, preserve the locked files, describe the repair and do not change the design or fit.

