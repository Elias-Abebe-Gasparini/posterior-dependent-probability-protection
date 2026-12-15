# CLINC150 confirmation

The [protocol](PROTOCOL.md), [lock](LOCK.json) and [access record](official/access.json) document a local freeze before the first official test retrieval. They do not constitute an external preregistration. Both ordered tests met their prespecified criteria. See [the decision record](official/decision.json) and [the independent recount](official/audit.json). The latter was run after scoring.

## Scope of the results

Two of 4,500 in-scope test requests matched development text, leaving 4,498. Each appears once inside and nine times outside the adapted domain for each of three fits. The primary condition includes 121,446 outside and 13,494 in-domain evaluations per method. At matched strength after 12 in-domain labels out of 16, ordinary and posterior-dependent predictions made 1,061 and 945 outside-to-adapted errors. The fixed rule made 695. The difference in exact accuracy between posterior-dependent and fixed protection depends on the prevalence of subsequent in-domain requests.

[Policy results](official/policies.csv) · [Paired contrasts](official/contrasts.csv) · [Traffic mixes](official/traffic.csv) · [Domain and seed results](official/domain_seed.csv) · [Descriptive crossings](official/crossings.csv)

## Offline replay and array layout

Use [the offline verifier](../README.md) from the repository root. The `official/decisions.npz` fields `pred`, `nll`, `ratio` and `act` have axes alignment, feedback, seed, domain, method and query. The archive supplies labels for each axis. `truth` and `uids` identify each query's label index and text digest. `mask` encodes domain membership. `ratio` is the minimum outside probability relative to the frozen predictor, with numerical tolerance 1e-10. The embeddings contain numeric features, digests and intent labels. No original utterances or encoder weights are included.

## Rechecking the original lock with external inputs

The offline command checks all 17 distributed locked files. Two input parquet files are deliberately omitted. To check all 19 files, use a separate working copy of this directory and install Requests. The following retrieves the two original development inputs from the pinned provider revision. The test file is needed only for the optional original recount.

```sh
python -B -c "from prepare import get,BASE,IN; [get(BASE+s+'-00000-of-00001.parquet',IN/(s+'.parquet')) for s in ('train','validation')]"
python -B seal.py
python -B report.py
python -B -c "from prepare import get,BASE,ROOT; get(BASE+'test-00000-of-00001.parquet',ROOT/'official/test.parquet')"
python -B audit_after.py
```

The report and recount write fresh outputs in that working copy. The archived audit includes a timestamp. Preserve the release copy for byte-level checks.

## Independent rerun from public inputs

Use a fresh directory, copying only `prepare.py`, `learner.py`, `evaluate.py`, `report.py`, `seal.py` and `PROTOCOL.md`. The provided original lock and its evidence should be preserved unchanged. Use Python 3.13 with numpy 2.3.1, scipy 1.16.0, torch 2.7.0, transformers 4.51.3, huggingface-hub 0.36.0, tokenizers 0.21.1, safetensors, requests and pyarrow. Supply a local copy of sentence-transformers/all-MiniLM-L6-v2 at c9745ed1d9f207416be6d2e6f8de32d1f16199bf in the standard Hugging Face cache or set CLINC_ENCODER to its snapshot directory. The original run used the CPU. The data are the plus configuration at https://huggingface.co/datasets/clinc/clinc_oos and the authors' grouping from https://github.com/clinc/oos-eval . Cite Larson et al. (2019), https://doi.org/10.18653/v1/D19-1131 . CLINC150 data are licensed CC BY 3.0 by the dataset provider. Keep external data and model terms separate from the author's original code.

    python -B prepare.py
    python -B learner.py
    python -B evaluate.py --dry
    python -B seal.py
    python -B evaluate.py --official

Only the last command accesses the official test parquet. Its first operation is verification of the locked inputs. Do not copy a previous official directory into a fresh refit. A fresh lock has a different time and can have different hashes if numerical libraries, machine or model files differ. Dry-run outcomes are implementation checks on validation data. They are never evidence from the official test. The official files eligibility.json, verification.json and access.json document the cohort, independent checks and order of events. All inferential summaries are conditional on the three fits and the simulated feedback histories.

## Attribution

The intent taxonomy in `inputs/domains.json` is reproduced from [the authors' repository](https://github.com/clinc/oos-eval/blob/master/data/domains.json). The [CLINC dataset](https://huggingface.co/datasets/clinc/clinc_oos) is credited to Larson et al. (2019), [An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction](https://aclanthology.org/D19-1131/), under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The derived records reflect normalisation, overlap removal, encoding, fitting and scoring as specified in the protocol. The frozen [MiniLM encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) is distributed separately by its provider. Its revision and model-file hashes are recorded in [encoder metadata](development/encoder.json).
