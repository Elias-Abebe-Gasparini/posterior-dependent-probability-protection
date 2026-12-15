"""Fetch only after lock validation. Reuse the frozen heads and predict all eligible test queries."""
from common import *
from collections import Counter, defaultdict
from urllib.request import urlopen
import numpy as np
from run_pilot import evaluate
from scipy.special import softmax

def obtain(lock_hash):
    raw = INPUT / "banking77_test.csv"
    receipt = INPUT / "retrieval.json"
    INPUT.mkdir(exist_ok=True)
    if not receipt.exists():
        if raw.exists():
            raise ValueError("Unexpected source without a retrieval receipt")
        started = utc()
        with urlopen(SOURCE, timeout=60) as response:
            data = response.read()
        source_hash = hashlib.sha256(data).hexdigest()
        write_json(receipt, dict(requested_utc=started, received_utc=utc(), source_url=SOURCE,
                                 byte_count=len(data), sha256=source_hash, lock_sha256=lock_hash), exclusive=True)
        raw.write_bytes(data)
    meta = read_json(receipt)
    assert meta["lock_sha256"] == lock_hash and sha(raw) == meta["sha256"]
    assert meta["requested_utc"] >= read_json(ROOT/"LOCK.json")["locked_utc"]
    return raw

def eligible(raw, parts):
    train = {r["uid"] for r in parts}
    labels = sorted({r["intent"] for r in parts})
    rows = read_csv(raw)
    grouped = defaultdict(set)
    for r in rows:
        grouped[uid_for(r["text"])].add(r["category"])
    seen = set()
    kept = []
    audit = []
    for line, r in enumerate(rows, 2):
        uid = uid_for(r["text"])
        assert r["category"] in labels and r["text"].strip()
        if uid in train:
            reason = "training_overlap"
        elif len(grouped[uid]) > 1:
            reason = "conflicting_test_labels"
        elif uid in seen:
            reason = "same_label_duplicate"
        else:
            reason = "eligible"
            kept.append(dict(uid=uid, text=r["text"], intent=r["category"]))
        seen.add(uid)
        audit.append(dict(source_csv_record=line-1, uid=uid, intent=r["category"], disposition=reason))
    write_csv(OUT/"eligibility.csv", audit)
    counts = Counter(r["disposition"] for r in audit)
    raw_counts = Counter(r["category"] for r in rows)
    kept_counts = Counter(r["intent"] for r in kept)
    write_csv(OUT/"class_counts.csv", [dict(intent=lab, raw_count=raw_counts[lab], eligible_count=kept_counts[lab]) for lab in labels])
    write_json(OUT/"eligibility.json", dict(raw_rows=len(rows), unique_normalised_queries=len(seen),
               eligible=len(kept), dispositions=counts))
    assert set(r["uid"] for r in kept).isdisjoint(train)
    return kept, np.array(labels)

def encode(kept):
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(3)
    model = AutoModel.from_pretrained(str(SNAPSHOT), local_files_only=True).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True)
    texts = [r["text"] for r in kept]
    order = np.argsort([len(t) for t in texts], kind="stable")
    features = np.empty((len(kept),384), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0,len(order),48):
            idx = order[start:start+48]
            batch = tokenizer([texts[i] for i in idx], return_tensors="pt", padding=True,
                              truncation=True, max_length=128)
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (hidden*mask).sum(dim=1) / mask.sum(dim=1)
            features[idx] = torch.nn.functional.normalize(pooled,dim=1).cpu().numpy()
    assert np.isfinite(features).all() and np.allclose(np.linalg.norm(features,axis=1),1,atol=1e-5)
    np.savez_compressed(INPUT/"test_embeddings.npz", features=features, uids=[r["uid"] for r in kept])
    return features

def score(parts, kept, labels, features):
    with np.load(PILOT/"inputs/embeddings.npz") as enc:
        assert np.array_equal(enc["uids"], [r["uid"] for r in parts])
        pool = np.array([i for i,r in enumerate(parts) if r["partition"] == "history"])
        vectors = np.concatenate((enc["features"][pool], features)).astype(np.float64)
    hist_index = {parts[i]["uid"]: j for j,i in enumerate(pool)}
    x = np.column_stack((vectors,np.ones(len(vectors))))
    y = np.searchsorted(labels, [parts[i]["intent"] for i in pool] + [r["intent"] for r in kept])
    probe = np.arange(len(pool),len(x))
    heads = np.load(PILOT/"results/fitted_heads.npz")
    fits = read_json(PILOT/"results/fit_summary.json")
    logits = x @ heads["reference_weights"] / fits["reference"]["temperature"]
    q = softmax(logits,axis=1)
    frozen = dict(pred=q[probe].argmax(1), nll=-np.log(q[probe,y[probe]]), ratio=np.ones(len(probe)),
                  correct=np.zeros(len(probe),bool), w=np.zeros(len(probe)), v=np.zeros(len(probe)))
    paths = read_csv(OUT/"histories.csv")
    with (OUT/"paired_predictions.csv").open("w",encoding="utf-8",newline="") as fp:
        writer = None
        for family in FAMILIES:
            settings = fits["families"][family]
            support = np.isin(labels,settings["support"])
            amps = settings["amplitudes"]
            residual = (x @ heads[family+"_A"]) @ heads[family+"_B"]
            raw = {}
            for amp in set(amps.values()):
                z = logits.copy()
                z[:,support] += amp*residual
                p = softmax(z,axis=1)
                outside_ratio = p[:,~support]/q[:,~support]
                assert np.allclose(outside_ratio,outside_ratio[:,0,None],rtol=1e-10,atol=1e-12)
                raw[amp] = p
            for load in LOADS:
                block = [r for r in paths if r["family"] == family and r["workload"] == load]
                assert [int(r["history"]) for r in block] == list(range(64))
                traces = np.array([[hist_index[u] for u in r["query_uids"].split()] for r in block])
                salt = f"banking77:confirmation:{family}:{load}:"
                assignment = np.array([int(hashlib.sha256((salt+r["uid"]).encode()).hexdigest()[:12],16)%64 for r in kept])
                cache = {}
                for design in DESIGNS:
                    policy = {"frozen": frozen}
                    for arm in ARMS[1:]:
                        amp = amps[arm] if design == "separately_tuned" else amps["dynamic"]
                        if (arm,amp) not in cache:
                            cache[arm,amp] = evaluate(q,raw[amp],y,support,arm,traces,probe,assignment,check=True)
                        policy[arm] = cache[arm,amp]
                    for i,j in enumerate(probe):
                        row = dict(uid=kept[i]["uid"], family=family, workload=load, alignment=design,
                                   history=int(assignment[i]), truth=labels[y[j]], inside=int(support[y[j]]))
                        for arm,values in policy.items():
                            k = values["pred"][i]
                            row[arm+"_prediction"] = labels[k]
                            row[arm+"_into_S"] = int(support[k])
                            row[arm+"_correct"] = int(k==y[j])
                            row[arm+"_corrected"] = int(values["correct"][i])
                            for metric,name in (("nll","nll"),("ratio","outside_ratio"),("w","w"),("v","v")):
                                row[arm+"_"+name] = float(values[metric][i])
                        if writer is None:
                            writer = csv.DictWriter(fp,fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)

def main():
    digest = check_lock()
    raw = obtain(digest)
    if "--fetch-only" in sys.argv:
        print("Verified official source",sha(raw))
        return
    parts = read_csv(PILOT/"results/partitions.csv")
    kept,labels = eligible(raw,parts)
    features = encode(kept)
    score(parts,kept,labels,features)
    print("Scored eligible test queries:",len(kept),flush=True)

if __name__ == "__main__":
    main()

