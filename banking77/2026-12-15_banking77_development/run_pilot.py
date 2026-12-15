"""Run the BANKING77 development comparison. Only the pinned training CSV is accepted."""
import os
for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="2"
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from prepare_inputs import read_train
from reference_replay import replay

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
ARMS=("frozen","ordinary","fixed","dynamic")
FAMILIES=("card_payments","cash_withdrawals","transfers")
LOADS=("primary_75","natural","stress_100")
AMPLITUDES=(0.,.25,.5,1.)
RHO=.5

def hashed(key): return hashlib.sha256(key.encode()).hexdigest()
def dump(path,obj): path.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf-8")
def as_csv(path,rows):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def partition(ids,y):
    folds=np.full(len(y),-1)
    for k in np.unique(y):
        group=sorted(np.flatnonzero(y==k),key=lambda j:hashed("banking77-split-7715:"+ids[j]))
        cuts=[len(group)*x//100 for x in (40,60,70,80)]
        for fold,part in enumerate(np.split(group,cuts)): folds[part]=fold
    assert (folds>=0).all() and len(set(ids))==len(ids)
    return folds

def reference(x,y,train,valid):
    X=x[train]; Y=y[train]; k=77; d=x.shape[1]; pen=1e-4
    def objective(flat):
        w=flat.reshape(d,k); z=X@w
        loss=(logsumexp(z,axis=1)-z[np.arange(len(z)),Y]).mean()+.5*pen*np.sum(w*w)
        err=softmax(z,axis=1);err[np.arange(len(z)),Y]-=1
        grad=X.T@(err/len(z))+pen*w
        return loss,grad.ravel()
    res=minimize(objective,np.zeros(d*k),jac=True,method="L-BFGS-B",options=dict(maxiter=400,ftol=1e-10,gtol=5e-7))
    if not res.success:raise RuntimeError(res.message)
    w=res.x.reshape(d,k);raw=x@w
    scores={}
    for t in (.6,.8,1.,1.25,1.5):
        z=raw[valid]/t
        scores[t]=float((logsumexp(z,axis=1)-z[np.arange(len(z)),y[valid]]).mean())
    temp=min(scores,key=scores.get)
    return raw/temp,w,dict(temperature=temp,validation=scores,iterations=int(res.nit))

def fit_residual(x,y,z,adapt,support,seed):
    mask=adapt & support[y]
    X=x[mask]; Y=y[mask]; Z=z[mask]; rank=min(8,int(support.sum()))
    rng=np.random.default_rng(seed)
    A=rng.normal(0,.02,size=(x.shape[1],rank));B=np.zeros((rank,support.sum()))
    moment=[np.zeros_like(A),np.zeros_like(B)];variance=[np.zeros_like(A),np.zeros_like(B)]
    for step in range(1,121):
        h=X@A; a=Z.copy(); a[:,support]+=h@B
        e=softmax(a,axis=1); e[np.arange(len(e)),Y]-=1
        e=e[:,support]/len(Y)
        gradients=(X.T@(e@B.T)+.0001*A,h.T@e+.0001*B)
        for j,(param,grad) in enumerate(zip((A,B),gradients)):
            moment[j]=.9*moment[j]+.1*grad; variance[j]=.999*variance[j]+.001*grad**2
            param-=.03*(moment[j]/(1-.9**step))/(np.sqrt(variance[j]/(1-.999**step))+1e-8)
    return (x@A)@B,A,B

def supports(labels):
    out={name:[] for name in FAMILIES}
    for l in labels:
        if "card_payment" in l:out["card_payments"].append(l)
        if "cash_withdrawal" in l or l=="wrong_amount_of_cash_received":out["cash_withdrawals"].append(l)
        if "transfer" in l and "top_up" not in l:out["transfers"].append(l)
    assert len(set.union(*(set(v) for v in out.values())))==sum(map(len,out.values()))
    return out

def histories(pool,inside,load,seed):
    rng=np.random.default_rng(seed)
    inpool=pool[inside[pool]]; away=pool[~inside[pool]]
    traces=[]
    for _ in range(64):
        if load=="natural":
            trace=rng.choice(pool,16,replace=False)
        else:
            n=6 if load=="primary_75" else 8
            si=rng.choice(inpool,n*2,replace=False).reshape(2,n)
            so=rng.choice(away,(8-n)*2,replace=False).reshape(2,8-n)
            trace=np.concatenate([rng.permutation(np.r_[a,b]) for a,b in zip(si,so)])
        assert len(set(trace))==16
        traces.append(trace)
    return np.asarray(traces)

def distribution(q,p,support,w,v,arm):
    u=q[:,~support].sum(1); mass=p[:,~support].sum(1); r=mass/u
    if arm=="ordinary": c=np.zeros_like(w)
    elif arm=="fixed": c=np.full_like(w,RHO)
    else:c=np.maximum(0.,1-(1-RHO)/np.maximum(w,1e-300))
    correcting=r<c
    corrected_mass=np.maximum(mass,c*u)
    specialist=p.copy()
    specialist[:,~support]*=(corrected_mass/mass)[:,None]
    specialist[:,support]*=((1-corrected_mass)/p[:,support].sum(1))[:,None]
    local=(1-w[:,None])*q+w[:,None]*specialist
    issued=(1-v[:,None])*q+v[:,None]*local
    ratio=(issued[:,~support]/q[:,~support]).min(1)
    assert np.allclose(issued.sum(1),1.,atol=2e-12,rtol=0) and np.all(issued>0)
    if arm!="ordinary":assert ratio.min()>=RHO-1e-10
    return specialist,local,issued,ratio,correcting

def evaluate(q,p,y,support,arm,paths,idx,assign,check=False):
    a=np.zeros(len(paths));b=np.zeros(len(paths))
    decisions=[]; ratios=[]
    for t in range(16):
        if t==8:a.fill(0.)
        j=paths[:,t]; seq=np.arange(len(j));truth=y[j]
        s,m,h,r,_=distribution(q[j],p[j],support,expit(a),expit(b),arm)
        if check:decisions.append(h[0,truth[0]]);ratios.append(r[0])
        a+=np.log(s[seq,truth]/q[j,truth]);b+=np.log(m[seq,truth]/q[j,truth])
    if check:
        j=paths[0].reshape(2,8);y0=y[j]
        qy=np.take_along_axis(q[j],y0[...,None],axis=-1)[...,0]
        py=np.take_along_axis(p[j],y0[...,None],axis=-1)[...,0]
        u=q[j][:,:,~support].sum(-1);r=p[j][:,:,~support].sum(-1)/u
        audit=replay(-np.log(qy),-np.log(py),r,u,~support[y0],arm)
        assert np.allclose(audit["nll"].ravel(),-np.log(decisions),atol=1e-9)
        assert np.allclose(audit["ratio"].ravel(),ratios,atol=1e-9)
    w,v=expit(a[assign]),expit(b[assign])
    _,_,h,r,c=distribution(q[idx],p[idx],support,w,v,arm)
    return dict(pred=h.argmax(1),nll=-np.log(h[np.arange(len(idx)),y[idx]]),ratio=r,correct=c,w=w,v=v)

def main():
    OUT.mkdir(exist_ok=True)
    records=read_train(ROOT); uid=np.asarray(list(records))
    with np.load(ROOT/"inputs/embeddings.npz") as enc:
        assert np.array_equal(enc["uids"],uid)
        x=np.column_stack([enc["features"].astype("float64"),np.ones(len(uid))])
    labels=np.asarray(sorted({c for _,c in records.values()}));assert len(labels)==77
    y=np.searchsorted(labels,[c for _,c in records.values()])
    fold=partition(uid,y); partition_names=["reference","adaptation","tuning","history","development"]
    as_csv(OUT/"partitions.csv",[dict(uid=j,intent=labels[k],partition=partition_names[f]) for j,k,f in zip(uid,y,fold)])
    tuning=np.flatnonzero(fold==2);feedback=np.flatnonzero(fold==3);idx=np.flatnonzero(fold==4)
    z,wref,refmeta=reference(x,y,fold==0,tuning)
    q=softmax(z,axis=1);scenarios=supports(labels); fits={}; model_arrays={"reference_weights":wref}
    results=[]; history_records=[]; score_rows=[]
    for g,(family,ls) in enumerate(scenarios.items()):
        s=np.isin(labels,ls); inside=s[y]
        residual,A,B=fit_residual(x,y,z,fold==1,s,7715+g)
        model_arrays[family+"_A"]=A;model_arrays[family+"_B"]=B
        raw={}
        for amp in AMPLITUDES:
            logits=z.copy(); logits[:,s]+=amp*residual
            raw[amp]=softmax(logits,axis=1)
            assert np.allclose(raw[amp][:,~s]/raw[amp][:,~s].sum(1)[:,None],q[:,~s]/q[:,~s].sum(1)[:,None],atol=2e-12)
        def design(phase,items,li):
            salt=f"banking77:{phase}:{family}:{LOADS[li]}"
            seed=771500+100*g+10*li+(0 if phase=="tuning" else 1)
            paths=histories(feedback,inside,LOADS[li],seed)
            assigned=np.asarray([int(hashed(salt+':'+u)[:12],16)%64 for u in uid[items]])
            for key,history in enumerate(paths):history_records.append(dict(phase=phase,family=family,workload=LOADS[li],history=key,query_uids=" ".join(uid[history])))
            return paths,assigned
        paths,assigned=design("tuning",tuning,0)
        chosen={}
        for arm in ARMS[1:]:
            scores=[]
            for amp in AMPLITUDES:
                v=evaluate(q,raw[amp],y,s,arm,paths,tuning,assigned)
                losses=v["nll"];si=inside[tuning]
                loss=.75*losses[si].mean()+.25*losses[~si].mean()
                scores.append(float(loss));score_rows.append(dict(family=family,arm=arm,amplitude=amp,weighted_validation_nll=loss))
            chosen[arm]=AMPLITUDES[int(np.argmin(np.round(scores,12)))]
        fits[family]=dict(support=ls,amplitudes=chosen,adaptation_rows=int(((fold==1)&inside).sum()))
        for li,load in enumerate(LOADS):
            paths,assigned=design("development",idx,li)
            cache={}
            for alignment in ("aligned","common_amplitude"):
                policy={}
                policy["frozen"]=dict(pred=q[idx].argmax(1),nll=-np.log(q[idx,y[idx]]),ratio=np.ones(len(idx)),correct=np.zeros(len(idx),bool),w=np.zeros(len(idx)),v=np.zeros(len(idx)))
                for arm in ARMS[1:]:
                    amp=chosen[arm] if alignment=="aligned" else chosen["dynamic"]
                    key=(amp,arm)
                    if key not in cache:cache[key]=evaluate(q,raw[amp],y,s,arm,paths,idx,assigned,check=True)
                    policy[arm]=cache[key]
                for i,j in enumerate(idx):
                    row=dict(uid=uid[j],family=family,workload=load,alignment=alignment,history=int(assigned[i]),truth=labels[y[j]],inside=int(inside[j]))
                    for arm,values in policy.items():
                        k=values["pred"][i];row[arm+"_prediction"]=labels[k];row[arm+"_into_S"]=int(s[k]);row[arm+"_correct"]=int(k==y[j])
                        for metric,name in (("nll","nll"),("ratio","outside_ratio"),("w","w"),("v","v")):row[arm+"_"+name]=float(values[metric][i])
                        row[arm+"_corrected"]=int(values["correct"][i])
                    results.append(row)
        print("Finished",family,chosen,flush=True)
    as_csv(OUT/"paired_predictions.csv",results)
    as_csv(OUT/"histories.csv",history_records);as_csv(OUT/"validation_losses.csv",score_rows)
    np.savez_compressed(OUT/"fitted_heads.npz",**model_arrays)
    dump(OUT/"fit_summary.json",dict(partitions=dict(zip(partition_names,map(int,np.bincount(fold)))),reference=refmeta,families=fits,python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,protocol_sha256=hashlib.sha256((ROOT/"PROTOCOL.md").read_bytes()).hexdigest(),replay_reference_sha256=hashlib.sha256((ROOT/"reference_replay.py").read_bytes()).hexdigest()))
if __name__=="__main__":main()
