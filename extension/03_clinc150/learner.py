"""CLINC150 selection and replay. No evaluation-split reader in this module."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
from prepare import *
import csv,scipy,platform
from scipy.special import softmax,logsumexp,expit
from scipy.optimize import minimize
SEEDS=(15001,15002,15003)
WORK=('primary75','natural','half','all')
ARMS=('frozen','ordinary','fixed','dynamic','cap','issued')
AMPS=(0.,.25,.5,1.)
RHO=.5
def write(dest,rows):
    with dest.open('w',newline='',encoding='utf-8') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
def readdev():
    d=json.loads((IN/'domains.json').read_text());labels=np.array(sorted(sum(d.values(),[])))
    f=np.load(DEV/'features.npz')
    n=json.loads((DEV/'splits.json').read_text())['train']['n']
    return d,labels,np.column_stack([f['x'],np.ones(len(f['x']))]),np.searchsorted(labels,f['label']),f['uid'],n
def fitref(x,y,tr,va):
    X=x[tr];Y=y[tr];idx=np.arange(len(Y))
    def fun(t):
        W=t.reshape(X.shape[1],150); z=X@W
        v=(logsumexp(z,axis=1)-z[idx,Y]).mean()+.00005*(t@t)
        e=softmax(z,axis=1);e[idx,Y]-=1
        return v,(X.T@e/len(Y)+.0001*W).ravel()
    res=minimize(fun,np.zeros(x.shape[1]*150),jac=True,method='L-BFGS-B',options=dict(maxiter=350,ftol=1e-10,gtol=5e-7))
    assert res.success,str(res.message)
    w=res.x.reshape(x.shape[1],150);raw=x[va]@w
    tvals=[.6,.8,1.,1.25,1.5]
    scores=[float((logsumexp(raw/t,axis=1)-raw[np.arange(len(va)),y[va]]/t).mean()) for t in tvals]
    temp=tvals[np.argmin(scores)]
    return w/temp,dict(iterations=int(res.nit),temperature=temp,validation=scores)
def fitadapt(x,y,z,tr,mask,seed):
    ix=tr[mask[y[tr]]];X=x[ix];Y=y[ix];Z=z[ix]
    rng=np.random.default_rng(seed)
    A=rng.normal(0,.02,size=(x.shape[1],8));B=np.zeros((8,mask.sum()))
    m=[0.,0.];v=[0.,0.]
    for step in range(1,121):
        h=X@A;t=Z.copy();t[:,mask]+=h@B
        e=softmax(t,axis=1);e[np.arange(len(e)),Y]-=1
        g=e[:,mask]/len(Y)
        for j,(param,grad) in enumerate(((A,X.T@(g@B.T)+.0001*A),(B,h.T@g+.0001*B))):
            m[j]=.9*m[j]+.1*grad;v[j]=.999*v[j]+.001*grad**2
            param-=.03*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1.e-8)
    return A,B
def histories(pool,inside,load,seed):
    rng=np.random.default_rng(seed)
    a=pool[inside[pool]];b=pool[~inside[pool]]
    out=[]
    for _ in range(64):
        if load=='natural':out.append(rng.choice(pool,16,replace=False));continue
        n={'primary75':6,'all':8,'half':4}[load]
        i=rng.choice(a,2*n,replace=False).reshape(2,n)
        o=rng.choice(b,16-2*n,replace=False).reshape(2,8-n)
        out.append(np.r_[rng.permutation(np.r_[i[0],o[0]]),rng.permutation(np.r_[i[1],o[1]])])
    return np.array(out)
def assign(uids,phase,seed,family,load):
    key=f'clinc:{phase}:{seed}:{family}:{load}:'
    return np.array([int(hashlib.sha256((key+u).encode()).hexdigest()[:12],16)%64 for u in uids])
def mix(q,p,s,w,v,arm):
    if arm=='frozen':return q,q,q,np.ones(len(q)),np.zeros(len(q),bool)
    u=q[:,~s].sum(1);a=p[:,~s].sum(1);r=a/u
    assert np.max(np.abs(p[:,~s]/a[:,None]-q[:,~s]/u[:,None]))<1e-10
    k=w*v if arm=='issued' else w
    c=np.maximum(0.,1-(1-RHO)/np.maximum(k,1e-150))
    if arm=='fixed':c=np.full_like(k,RHO)
    elif arm in ('ordinary','cap'):c.fill(0.)
    wf=w if arm!='cap' else np.minimum(w,(1-RHO)/np.maximum(1-r,1e-150))
    b=np.maximum(a,c*u)
    spec=p.copy();active=(c>r)
    if active.any():
        spec[np.ix_(active,~s)]=q[np.ix_(active,~s)]*c[active,None]
        spec[np.ix_(active,s)]*=( (1-b[active])/p[np.ix_(active,s)].sum(1))[:,None]
    m=(1-wf[:,None])*q+wf[:,None]*spec
    h=(1-v[:,None])*q+v[:,None]*m
    ratio=(h[:,~s]/q[:,~s]).min(1)
    assert np.isfinite(h).all() and (h>0).all() and np.max(np.abs(h.sum(1)-1))<2e-12
    if arm!='ordinary':assert ratio.min()>=RHO-1.e-10
    return spec,m,h,ratio,active|(wf<w)
def posterior(q,p,y,s,path,arm):
    a=np.zeros(len(path));b=a.copy();rows=np.arange(len(a));minratio=1.
    for t in range(16):
        if t==8:a.fill(0.)
        j=path[:,t]; yy=y[j]; w=expit(a);v=expit(b)
        spec,m,h,ratio,act=mix(q[j],p[j],s,w,v,arm)
        minratio=min(minratio,float(ratio.min()))
        a+=np.log(spec[rows,yy]/q[j,yy])
        b+=np.log(m[rows,yy]/q[j,yy])
    return expit(a),expit(b),minratio
def specialist(z,s,delta,amp):
    raw=z.copy();raw[:,s]+=amp*delta
    return softmax(raw,axis=1)
def train():
    assert not (ROOT/'LOCK.json').exists()
    d,labels,x,y,uids,n=readdev();va=np.arange(n,len(y))
    assert len(labels)==150 and all(len(v)==15 for v in d.values())
    info={};scores=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed);fold=np.full(len(y),-1)
        for l in range(150):
            ids=rng.permutation(np.where(y[:n]==l)[0])
            assert len(ids)>=70
            for j,ix in enumerate(np.split(ids,[int(.6*len(ids)),int(.8*len(ids))])):fold[ix]=j
        tr,ad,pool=[np.where(fold==j)[0] for j in range(3)]
        w,refinfo=fitref(x,y,tr,va);z=x@w
        mod={'weights':w,'fold':fold}
        print(seed,'reference fitted',refinfo,flush=True)
        meta={'ref':refinfo,'choices':{}}
        for g,family in enumerate(sorted(d)):
            s=np.isin(labels,d[family]);inside=s[y]
            A,B=fitadapt(x,y,z,ad,s,100*seed+g);mod[family+'_A']=A;mod[family+'_B']=B
            for j,load in enumerate(WORK):
                mod[family+'_'+load]=histories(pool,inside,load,1000*seed+10*g+j)
            tuning=histories(pool,inside,'primary75',1000*seed+10*g+4)
            who=assign(uids[va],'validation',seed,family,'primary75')
            sel=np.r_[tuning.ravel(),va];path=np.arange(tuning.size).reshape(tuning.shape)
            q=softmax(z[sel],axis=1);delta=x[sel]@A@B
            loss={k:[] for k in ARMS[1:]}
            for amp in AMPS:
                p=specialist(z[sel],s,delta,amp)
                for k in ARMS[1:]:
                    wl,vl,_=posterior(q,p,y[sel],s,path,k)
                    h=mix(q[tuning.size:],p[tuning.size:],s,wl[who],vl[who],k)[2]
                    ll=-np.log(h[np.arange(len(va)),y[va]])
                    score=.75*ll[inside[va]].mean()+.25*ll[~inside[va]].mean()
                    loss[k].append(float(score))
                    scores.append(dict(seed=seed,domain=family,arm=k,amplitude=amp,validation_nll=float(score)))
            meta['choices'][family]={k:AMPS[int(np.argmin(np.round(t,12)))] for k,t in loss.items()}
            print(seed,family,meta['choices'][family],flush=True)
        info[str(seed)]=meta;np.savez_compressed(DEV/f'fit{seed}.npz',**mod)
        dump(DEV/'fit.json',info);write(DEV/'selection.csv',scores)
    dump(DEV/'runtime.json',dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__))
    print('Training complete',len(scores),flush=True)
if __name__=='__main__':train()

