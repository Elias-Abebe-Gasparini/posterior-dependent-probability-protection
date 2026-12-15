# Reproducing the BANKING77 confirmation

[Results](RESULTS.md) · [Design and decision criteria](PROTOCOL.md) · [Pre-access lock](LOCK.json) · [Source retrieval receipt](inputs/retrieval.json) · [Independent replay checks](results/verification.json)

Keep this directory next to `2026-12-15_banking77_development`. The two experiments share the original frozen model, saved training embeddings, fitted heads, family definitions and previously implemented causal replay. The development directory supplies the exact packages in `requirements.txt`. The pinned encoder snapshot is `sentence-transformers/all-MiniLM-L6-v2` at revision `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`. Use the pilot environment or equivalent versions, and set `BANKING77_ENCODER` if the pinned snapshot is outside the default Hugging Face cache. Run with Python assertions enabled.

## Reproducing the results

Use a working copy of the experiment with its adjacent pilot directory. The original, locally timestamped `LOCK.json` and `LOCK.sha256` are part of the evidence. Preserve them on replay. Before scoring or analysis the scripts verify the code, fitted inputs, encoder assets and feedback histories against the pre-access lock.

```sh
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -B confirm.py
python -B analyse.py
python -B verify_cached.py
```

With the archived source CSV and receipt, these commands run offline. The first command encodes the eligible queries and reconstructs every prediction. The second reproduces the tables, intervals and decisions directly from the saved paired predictions. The third invokes the original locked verifier with a read cache for compressed arrays. It uses explicit posterior probability updates to check an evenly spaced audit sample and independently recounts both primary discordances from all saved class predictions. For a byte-level archive check run `sha256sum -c SHA256SUMS` from this directory. The verification timestamp changes on a rerun.

The original preparation ran `python -B lock.py` once before acquisition. This creates a new lock only in a clean experiment directory, using exclusively the development inputs. The official source URL is fixed by upstream Git commit in the protocol. `inputs/retrieval.json` records the request and response times, original file SHA-256, byte count and lock SHA-256. These are local provenance records.

## Archived data

- `results/eligibility.csv` records each official CSV row and its disposition. `results/class_counts.csv` gives raw and eligible counts by intent. `inputs/test_embeddings.npz` contains the resulting frozen features indexed by normalised query hashes.
- `results/histories.csv` identifies the 16 training queries in each feedback history, in order. All plans include the same 64 histories per family and traffic condition for every policy.
- `results/paired_predictions.csv` records top-1 intent, exact correctness, cross-family routing, log loss, minimum issued-to-reference probability ratio on outside intents, local and outer pre-probe weights, and specialist projection status by arm. Each query appears once per family, workload and alignment. The `_corrected` columns count projections and the `_correct` columns count exact top-1 predictions.
- `results/family_contrasts.csv` and `results/paired_summary.csv` give per-family and equal-family contrasts, respectively. A positive routing difference means fewer outside-to-adapted misroutes under the named arm than its baseline. A positive in-family accuracy difference means greater exact intent accuracy. All tabulated uncertainty intervals are paired by query.
- `results/policy_results.csv` gives the four absolute operating points. `results/decision.json` evaluates each frozen criterion; `results/verification.json` records the numerical checks.

The original BANKING77 requests and labels are from [PolyAI's dataset](https://github.com/PolyAI-LDN/task-specific-datasets/tree/9d081458ff52e53cf7e848f414e6e9344e4e6696/banking_data). The benchmark is described in [Casanueva et al. (2020)](https://aclanthology.org/2020.nlp4convai-1.5/). Feedback order and traffic concentrations in this experiment are simulated.
