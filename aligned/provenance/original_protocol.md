# Locked untouched confirmation: aligned dynamic versus aligned fixed protection

**23 November 2026. Author-side prospective protocol; not external preregistration.**

This protocol follows an outcome-blind source-eligibility audit. No neural features or predictions on the selected new panel have been computed. The previous confirmation and development outcomes are known; the present panel has not been used for project fitting, feature scaling, validation selection, development or earlier reported evaluation according to the archived exclusions. The primary question is whether the already aligned dynamic procedure has lower mean log loss than the equally aligned fixed-floor procedure on this new holdout.

## Frozen procedures and comparison

Retain GPT-2 small and Pythia-70M-deduped on SciQ and CodeSearchNet Python, with three already fitted draws per model–corpus setting. Use the exact heads selected in `../2026-11-23_development/records/<model>_<corpus>/draw_<n>/selection.json` by each complete predictor's own guide NLL. Each selection previously had the same 31-candidate bank, rank eight, 8,192 fitting targets, optimiser menu and guide panel. In all twelve combinations, the dynamic and fixed selectors chose the same candidate; lock that fact and the corresponding head bytes before evaluation. No refitting, retuning, draw selection, new validation search, floor adjustment or protected fallback is included.

The floor is rho=0.5. Each procedure retains its own causal local and outer posterior states. Reset local odds to zero at each 32-target passage and initialise outer odds to zero once at the beginning of each new setting–draw stream. Do not carry guide or development posterior states into this holdout. Reveal each target only after forming its prediction. Keep neural weights fixed during replay.

Use the original pinned model/data snapshots, float32 backbone and head arithmetic, float64 probability arithmetic and the local NVIDIA GeForce MX150 for frozen feature extraction. Cached feature extraction is performed once per model–corpus setting and shared across the three fitted heads. This is an evaluation of the locked fitted procedures, not a new training-panel replication or a serving-latency benchmark.

## New panel and provenance

The panel contains exactly **1,024 distinct source documents**: **512 SciQ documents** and **512 Python documents from 512 distinct repositories**. It yields **196,608 setting–draw–position evaluations per procedure** (1,024 documents × 2 models × 3 fitted draws × 32 targets), **6,144 setting–draw passages**, and four model–corpus settings. Repeated model/draw evaluations do not create additional independent source documents.

The outcome-blind audit found 2,250 eligible unused SciQ documents. The Python selection examined 516 hash-ordered unused candidate repositories to obtain 512 with an eligible document. The intended target of 512 per corpus is met, so there is no sample-size reduction or subsequent enlargement. All selected observations stay in the final denominators. There is no outcome-dependent exclusion, censoring, early stopping or sequential significance monitoring.

The publisher's official test split is not the definition of this holdout. The new SciQ documents originate from 443 published train rows and 69 validation rows. Python documents originate from 455 train, 31 validation and 26 test rows. These rows/repositories were unused in the recorded project work. Report this split provenance rather than labelling the whole panel as an official-test sample. Absence from language-model pretraining, semantic deduplication and all near-duplicate independence are not claimed.

Selection follows the pre-written `ELIGIBILITY_PLAN.md`: fixed SHA-256 ordering of eligible SciQ source rows; fixed SHA-256 ordering of unused Python repositories, with a hash-ordered eligible source document per repository. The Python estimand therefore concerns this repository-balanced sampling design, rather than the earlier panel's document-weighted design with up to two functions per repository. Do not pool the old and new panels to restore significance.

Exclude the archived historical normalised-source hashes and repository identities, plus all 795 documents and associated repositories from the recent all-role manifest. Development reused that manifest and added no sources. Deduplicate selected normalised text globally. Reject exact 65-token window collisions with that recent all-role manifest or another selected new document. The complete selection manifest, texts, offsets, token windows, source splits and exclusion audit are saved before neural evaluation.

Normalise SciQ whitespace and Python line endings as before. Exclude empty sources or sources longer than 60,000 characters. Tokenise the first 9,000 characters and require at least 65 tokens under both pinned tokenisers. Choose one deterministic 65-token window per source and model; predict its last 32 targets after the preceding context. These are fixed teacher-forced observations, not greedy generated answers.

## Primary estimand and analysis

The single primary contrast is **aligned dynamic minus equally aligned fixed mean NLL**, in nats/token. Average the three fitted-draw contrasts within each setting, then average the four settings equally. Negative values favour dynamic protection. Document denominators are equal here, but the analysis will retain the explicit equal-setting/equal-draw definition.

The primary 95% paired percentile interval uses **20,000 bootstrap replicates**, seed **2026112303**. Resample the 512 SciQ documents and the 512 Python repository clusters independently by corpus. Couple each corpus's resampling weights across both models, all three fitting draws and both procedures. Recompute complete-stream likelihood from the resampled local passage likelihood ratios for every replicate; do not resample stored outer-state target losses as though independent. The primary interval is conditional on the twelve locked heads and four settings.

An upper endpoint below zero supports lower average loss for these locked procedures under this sampling design. A lower endpoint above zero supports higher average loss. An interval spanning zero is inconclusive; it is not evidence of equality. Report the magnitude and interval regardless of direction. No application-specific practical-effect threshold is invented, and statistical significance alone does not establish practical importance or generality across models.

Pre-specified secondary summaries are per-corpus, per-model and per-setting/per-draw differences; absolute NLLs relative to the frozen reference; realised outside-target and context-wide floor breaches; projection frequencies; passage and stream bound audits; and inside/outside target contributions to the loss difference. Their intervals are descriptive and unadjusted, not additional primary hypothesis tests. Report all of them.

Also report a secondary crossed bootstrap that resamples the three fitting draws independently within each setting, coupled across compared procedures, using the same document/repository replicates. Three previously fitted draws give only a coarse assessment of fitting variability and do not represent resampling training documents. An additional pre-specified diagnostic repeats the full primary analysis after removing each model in turn, reported as the per-model summaries; it cannot replace the full primary contrast.

## Causality, checks and computational boundaries

Before new scoring, verify the current causal replay against every archived original confirmation arm, verify independent full-vector calculations on synthetic inputs, and verify frozen feature extraction against saved old-panel features. These checks use old or synthetic observations only. Lock the final source, protocol, manifest, dependency versions and head hashes before any new feature extraction. A programming or numerical failure must be recorded and corrected transparently; it must not be turned into a dropped observation or a changed primary analysis.

Use a 1e-10 numerical tolerance for empirical floor-breach counts and a 1e-8 nats tolerance for sequence-bound checks. Any non-finite prediction or failed identity stops the run for investigation. Retain run logs and completed input files; never quietly substitute a model, head, sample, precision or shorter horizon.

Save frozen feature caches, raw target/group probabilities, per-token causal weights and losses, per-document scores, all setting–draw summaries, bootstrap replicates, receipts and a readable result report in this folder. The protocol is time-stamped and hashed locally, not registered with an independent registry. Keep all original results separate and leave manuscript revision until this evaluation is complete and interpreted.
