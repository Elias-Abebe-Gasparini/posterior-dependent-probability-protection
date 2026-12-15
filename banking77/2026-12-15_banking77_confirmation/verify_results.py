"""Audit denominators and sampled predictions independently of the batch evaluator."""
from common import *
from collections import Counter, defaultdict
import numpy as np
from scipy.special import softmax

def main():
    digest = check_lock()
    meta = read_json(INPUT/"retrieval.json")
    assert meta["sha256"] == sha(INPUT/"banking77_test.csv") and meta["lock_sha256"] == digest
    parts = read_csv(PILOT/"results/partitions.csv")
    train = {r["uid"] for r in parts}
    raw = read_csv(INPUT/"banking77_test.csv")
    official = defaultdict(set)
    for r in raw:
        official[uid_for(r["text"])].add(r["category"])
    gold = {k:next(iter(v)) for k,v in official.items() if k not in train and len(v)==1}
    audit = read_csv(OUT/"eligibility.csv")
    assert len(raw) == len(audit)
    for r,a in zip(raw,audit):
        assert uid_for(r["text"])==a["uid"] and r["category"]==a["intent"]
    assert {r["uid"]:r["intent"] for r in audit if r["disposition"]=="eligible"}==gold
    fits = read_json(PILOT/"results/fit_summary.json")
    labels = sorted({r["intent"] for r in parts})
    with np.load(PILOT/"inputs/embeddings.npz") as enc:
        feedback = {r["uid"]:(enc["features"][i],labels.index(r["intent"])) for i,r in enumerate(parts) if r["partition"]=="history"}
    with np.load(INPUT/"test_embeddings.npz") as enc:
        probes = {uid:(vec,labels.index(gold[uid])) for uid,vec in zip(enc["uids"],enc["features"])}
    assert set(probes)==set(gold) and len(feedback)==999
    paths = {}
    for r in read_csv(OUT/"histories.csv"):
        key = r["family"],r["workload"],int(r["history"])
        path = r["query_uids"].split()
        assert len(set(path))==len(path)==16 and set(path)<=feedback.keys()
        if key[1]!="natural":
            count = 6 if key[1]=="primary_75" else 8
            for block in (path[:8],path[8:]):
                assert sum(labels[feedback[u][1]] in fits["families"][key[0]]["support"] for u in block)==count
        paths[key] = path
    assert len(paths)==576
    # Sample spread through the sorted requests without using gold labels or model outputs.
    sample_ids = set(np.array(sorted(gold))[np.linspace(0,len(gold)-1,12,dtype=int)])
    heads = np.load(PILOT/"results/fitted_heads.npz")
    def raw_probs(family,vector,amplitude,support):
        x = np.append(vector.astype(float),1)
        z = x @ heads["reference_weights"] / fits["reference"]["temperature"]
        frozen = softmax(z)
        z[support] += amplitude * (x @ heads[family+"_A"] @ heads[family+"_B"])
        return frozen,softmax(z)
    maxerr = 0.
    replayed = 0
    counts = defaultdict(Counter)
    changes = defaultdict(set)
    with (OUT/"paired_predictions.csv").open(newline="",encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            uid,family,load,design = (r[n] for n in ("uid","family","workload","alignment"))
            assert r["truth"]==gold[uid]
            family_set = set(fits["families"][family]["support"])
            outside = gold[uid] not in family_set
            assert outside == (r["inside"]=="0")
            assigned = int(hashlib.sha256(f"banking77:confirmation:{family}:{load}:{uid}".encode()).hexdigest()[:12],16)%64
            assert assigned == int(r["history"])
            if load=="primary_75" and outside:
                c = counts[design,family]
                before = r["ordinary_prediction"] in family_set
                after = r["dynamic_prediction"] in family_set
                c.update(dict(outside_n=1, prevented=int(before and not after), introduced=int(after and not before)))
                if before != after:
                    changes[design].add(uid)
            if uid not in sample_ids:
                continue
            support = np.isin(labels,list(family_set))
            records = [feedback[k] for k in paths[family,load,assigned]] + [probes[uid]]
            for arm in ARMS:
                amp = 0 if arm=="frozen" else fits["families"][family]["amplitudes"][arm if design=="separately_tuned" else "dynamic"]
                v = .5
                for step,(x,y) in enumerate(records):
                    if step in (0,8):
                        w = .5
                    q,p = raw_probs(family,x,amp,support)
                    u = q[~support].sum()
                    need = 0 if arm in ("frozen","ordinary") else .5*u if arm=="fixed" else max(0.,(.5*u-(1-w)*u)/max(w,1e-300))
                    mass = p[~support].sum()
                    if mass < need:
                        p[~support] *= need/mass
                        p[support] *= (1-need)/p[support].sum()
                    local = (1-w)*q + w*p
                    h = (1-v)*q + v*local
                    if step==16:
                        assert labels[h.argmax()]==r[arm+"_prediction"]
                        checks = {"nll":-np.log(h[y]),"outside_ratio":(h[~support]/q[~support]).min(),
                                  "w":0 if arm=="frozen" else w,"v":0 if arm=="frozen" else v}
                        maxerr = max(maxerr,*(abs(float(r[arm+"_"+field])-x) for field,x in checks.items()))
                        replayed += 1
                    else:
                        w = w*p[y]/local[y]
                        v = v*local[y]/h[y]
    assert replayed==len(sample_ids)*len(FAMILIES)*len(DESIGNS)*len(LOADS)*len(ARMS) and maxerr<1e-8
    for r in read_csv(OUT/"family_contrasts.csv"):
        if (r["workload"],r["arm"],r["baseline"])==("primary_75","dynamic","ordinary"):
            c = counts[r["alignment"],r["family"]]
            assert all(int(r[k])==c[k] for k in ("outside_n","prevented","introduced"))
    for r in read_csv(OUT/"paired_summary.csv"):
        if (r["workload"],r["arm"],r["baseline"])==("primary_75","dynamic","ordinary"):
            assert int(r["distinct_outside_switches"]) == len(changes[r["alignment"]])
    write_json(OUT/"verification.json",dict(lock_sha256=digest, source_sha256=meta["sha256"],
               eligible_count=len(gold), independently_replayed_predictions=replayed,
               all_sampled_top1_agree=True, max_absolute_numeric_error=maxerr, both_primary_recounts_agree=True,
               all_probe_assignments_verified=True, feedback_training_only=True, verification_utc=utc()))
    print("Independent verification passed",replayed,maxerr)

if __name__=="__main__":
    main()

