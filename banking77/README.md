# BANKING77 intent routing

After 12 of 16 feedback requests came from the adapted intent family, posterior-dependent protection at matched specialist strength prevented 21 outside-to-family routing errors and introduced none across 8,376 eligible outside-family evaluations. Seventeen changes recovered the exact intent. The equal-family reduction was 2.54 errors per 1,000 (95% paired interval 1.47 to 3.70). Separate development tuning gave a larger policy difference of 6.55 per 1,000 (4.78 to 8.42). The lower fixed-floor misroute rate came with lower accuracy on adapted intents.

[Official-test report](2026-12-15_banking77_confirmation/RESULTS.md) · [Locked protocol](2026-12-15_banking77_confirmation/PROTOCOL.md) · [Paired contrasts](2026-12-15_banking77_confirmation/results/paired_summary.csv) · [Development protocol](2026-12-15_banking77_development/PROTOCOL.md)

## Offline verification from saved predictions

From the repository root, install NumPy 2.3.1 and pandas 2.2.3 under Python 3.13, then run:

```sh
python -B banking77/reproduce.py
```

This checks the BANKING77 entries in the repository manifest and recomputes 24 policy, strength and workload comparisons and their paired query-bootstrap intervals from the archived top-1 decisions. No upstream download or encoder is needed. The unique sampling unit is the request, shared across evaluations of card payments, cash withdrawals and transfers. There were 3,072 eligible requests and 9,216 request–family evaluations per workload. The histories are simulated from the reserved training pool.

## Replay from the frozen heads or raw requests

Install the experiment's [pinned packages](2026-12-15_banking77_development/requirements.txt). Obtain the [pinned sentence encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/c9745ed1d9f207416be6d2e6f8de32d1f16199bf) in the standard Hugging Face cache or point `BANKING77_ENCODER` at that snapshot. For a fresh working directory, run:

```sh
python -B banking77/reproduce.py --prepare banking77-replay
cd banking77-replay/2026-12-15_banking77_confirmation
python -B verify_cached.py
python -B confirm.py
python -B analyse.py
```

Preparation obtains the two original BANKING77 CSVs from the pinned upstream commit, verifies their hashes and restores the original paired-prediction file from its lossless gzip copy. The first verification reconstructs 864 sampled predictions from saved representations and fitted heads and recounts all primary discordances. The next two commands re-encode the official requests with the supplied encoder, replay the fixed policies and recompute the full analysis. Use a disposable working directory, since reruns write results there. Library and CPU differences can affect the final floating-point digits.

The original local lock and download receipt preserve the order of the confirmation protocol and official test access. The original experiment manifests describe the author's complete local experiments. The repository-level manifest enumerates the released subset. The development subtree supplies the project-generated inputs of the confirmation lock, fitting code, split IDs and selected strengths. It includes a saved bank of training representations and fitted classifier heads; the repository contains no original request texts or pretrained encoder weights. The test subtree also includes the per-class exclusions, locked training-only histories and compressed per-query policy predictions, with normalised query hashes serving as identifiers.

## Attribution

BANKING77 was introduced by Iñigo Casanueva, Tadas Temčinas, Daniela Gerz, Matthew Henderson and Ivan Vulić. Request labels and representations correspond to the [PolyAI dataset](https://github.com/PolyAI-LDN/task-specific-datasets/tree/9d081458ff52e53cf7e848f414e6e9344e4e6696/banking_data). The authors' [dataset paper](https://aclanthology.org/2020.nlp4convai-1.5/) describes its collection. Representations were derived with [Sentence Transformers' all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). The repository's MIT terms cover original code and its CC BY 4.0 terms cover original derived numerical data. Source data, encoder and software dependencies retain their providers' terms.

