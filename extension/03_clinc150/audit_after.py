"""Independent recount of the saved official decisions. No fitting or model changes."""
from pathlib import Path
import numpy as np,json,hashlib,csv
from seal import verify,now
root=Path(__file__).resolve().parent
o=root/'official'
def read(name):return json.loads((o/(name+'.json')).read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
locked=verify();access=read('access');entry=read('decision')
assert access['locked']==locked['locked_utc']<access['retrieval_started']
assert sha(root/'LOCK.json')==access['lock_sha256']=='b8fd6f458a08d2eb4bcdb9077851b0f19594fef8be1e43a368966380850eb620'
assert sha(o/'test.parquet')==read('eligibility')['sha256']
data=dict(np.load(o/'decisions.npz'));truth=data['truth'];mask=data['mask']
n=len(truth);assert n==len(set(data['uids']))==entry['request_count']
assert data['pred'].shape==(2,4,3,10,6,n)
assert list(data['arms'])==['frozen','ordinary','fixed','dynamic','cap','issued']
stats=list(csv.DictReader((o/'policies.csv').open()))
seeds=list(csv.DictReader((o/'domain_seed.csv').open()))
assert len(stats)==48 and len(seeds)==1440
for table in (stats,seeds):
    for line in table:
        aa=list(data['alignments']).index(line['alignment']);hh=list(data['loads']).index(line['workload'])
        k=list(data['arms']).index(line['method'])
        ss=range(3) if 'seed' not in line else [list(data['seeds']).index(int(line['seed']))]
        ds=range(10) if 'domain' not in line else [list(data['domains']).index(line['domain'])]
        total=np.zeros(5,dtype=int)
        for i in ss:
            for d in ds:
                yh=data['pred'][aa,hh,i,d,k];ins=mask[d,truth];correct=(yh==truth)
                total+=np.array([ins.sum(),(~ins).sum(),np.count_nonzero(ins&correct),np.count_nonzero(~ins&correct),np.count_nonzero(~ins&mask[d,yh])])
        keys=['in_n','out_n','inside_correct','outside_correct','misroutes'] if 'seed' not in line else ['in_n','out_n','in_correct','out_correct','misroutes']
        assert list(total)==[int(line[key]) for key in keys]
p=data['pred'][0,0];inok=np.zeros((2,6,n));m=np.zeros((6,n))
for d in range(10):
    for j in range(6):
        hits=(p[:,d,j,:]==truth)
        for r in range(2):inok[r,j]+=(hits&(mask[d,truth]==bool(r))).sum(axis=0)
        m[j]+=(mask[d,p[:,d,j,:]]&~mask[d,truth]).sum(axis=0)
u=(m[1]-m[3])*1000/27
v=(.75*(inok[1,3]-inok[1,2])/3+.25*(inok[0,3]-inok[0,2])/27)*100
b=np.empty((5000,2));rng=np.random.default_rng(150770)
for j in range(5000):
    idx=rng.integers(0,n,size=n);b[j]=[u[idx].mean(),v[idx].mean()]
for j,(metric,k,key) in enumerate([(u,'misroutes','per_1000'),(v,'accuracy','difference_pp')]):
    assert abs(metric.mean()-entry[k][key])<1e-10
    assert np.allclose(np.percentile(b[:,j],[2.5,97.5]),[entry[k]['lo'],entry[k]['hi']],rtol=0,atol=1e-10)
minimum=float(np.min(data['ratio'][:,:,:,:,[0,2,3,4,5],:]));assert minimum>=.5-1e-10
result=dict(checked_utc=now(),lock=access['lock_sha256'],locked_utc=access['locked'],first_retrieval_utc=access['retrieval_started'],decision_sha256=sha(o/'decisions.npz'),aggregate_rows=len(stats),domain_seed_rows=len(seeds),resamples=5000,distinct_requests=n,minimum_protected_ratio=minimum,independent_predictions=read('verification')['checks'],status='passed')
(o/'audit.json').write_text(json.dumps(result,indent=2))
print(result)

