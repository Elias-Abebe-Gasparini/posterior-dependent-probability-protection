from learner import *
from seal import verify,now
def independent(q,p,yt,mask,seq,arm):
    w=v=.5
    for t,j in enumerate(seq):
        if t==8:w=.5
        a=q[j];b=p[j];u=sum(a[~mask]);r=sum(b[~mask])/u
        if arm=='frozen':return int(np.argmax(q[seq[-1]]))
        k=w*v if arm=='issued' else w
        threshold=RHO if arm=='fixed' else (0 if arm in ['cap','ordinary'] or k==0 else max(0,1-(1-RHO)/k))
        dist=b.copy()
        if r<threshold:
            dist[~mask]=threshold*a[~mask]
            dist[mask]=b[mask]*(1-threshold*u)/sum(b[mask])
        local_w=min(w,(1-RHO)/(1-r)) if arm=='cap' and r<1 else w
        m=a+local_w*(dist-a)
        h=a+v*(m-a)
        if t==16:return int(np.argmax(h))
        i=yt[j]
        v=v*m[i]/h[i]
        w=w*dist[i]/((1-w)*a[i]+w*dist[i])
def predict(xp,yp,ids,dry=False):
    d,l,x,y,uid0,n=readdev()
    choices=json.loads((DEV/'fit.json').read_text())
    seeds=SEEDS[:1] if dry else SEEDS
    work=WORK[:1] if dry else WORK
    dom=sorted(d);masks=np.array([np.isin(l,d[g]) for g in dom])
    assert np.all(masks.sum(0)==1)
    N=len(yp);sh=(2,len(work),len(seeds),len(dom),len(ARMS),N)
    pred=np.full(sh,-1,dtype=np.int16);nll=np.zeros(sh,dtype='float32')
    ratio=np.zeros(sh,dtype='float64');act=np.zeros(sh,dtype='bool')
    checks=0;feedback_min=1.
    for i,seed in enumerate(seeds):
        with np.load(DEV/f'fit{seed}.npz') as par:
            for g,family in enumerate(dom):
                s=masks[g];chosen=choices[str(seed)]['choices'][family]
                paths=np.array([par[family+'_'+load] for load in work])
                assert (par['fold'][paths]==2).all()
                hist,inv=np.unique(paths,return_inverse=True);inv=inv.reshape(paths.shape)
                xx=np.vstack([x[hist],xp]);labels=np.r_[y[hist],yp]
                z=xx@par['weights'];delta=xx@par[family+'_A']@par[family+'_B']
                q=softmax(z,axis=1);b=len(hist);ind=np.arange(N)
                policies={}
                for ai in (0,1):
                    for j,arm in enumerate(ARMS):
                        amp=0. if j==0 else chosen['dynamic' if ai==0 else arm]
                        policies.setdefault((amp,arm),[]).append((ai,j))
                cache={amp:specialist(z,s,delta,amp) for amp in set(k[0] for k in policies)}
                for h,load in enumerate(work):
                    wh=assign(ids,'dry' if dry else 'official',seed,family,load)
                    for (amp,arm),targets in policies.items():
                        p=cache[amp];wl,vl,fr=posterior(q,p,labels,s,inv[h],arm)
                        if arm!='ordinary':feedback_min=min(feedback_min,fr)
                        _,_,dist,rat,a=mix(q[b:],p[b:],s,wl[wh],vl[wh],arm)
                        yh=dist.argmax(1);log=-np.log(dist[ind,yp])
                        for r in [0,N//2]:
                            alt=independent(q,p,labels,s,np.r_[inv[h,wh[r]],r+b],arm)
                            assert alt==yh[r],(seed,g,h,arm,alt,yh[r])
                            checks+=1
                        for ai,j in targets:
                            key=(ai,h,i,g,j)
                            pred[key]=yh;nll[key]=log;ratio[key]=rat;act[key]=a
                print('Scored',seed,family,flush=True)
    assert (pred>=0).all() and np.isfinite(nll).all() and np.isfinite(ratio).all()
    return dict(pred=pred,nll=nll,ratio=ratio,act=act,truth=yp,uids=ids,mask=masks,labels=l,domains=np.array(dom),arms=np.array(ARMS),seeds=np.array(seeds),loads=np.array(work),alignments=np.array(['matched','tuned'])),dict(checks=checks,protected_feedback_minimum=feedback_min,probe_rows=N,shape=list(sh))
def main():
    from report import analyse
    if sys.argv[1:] == ['--dry']:
        assert not (ROOT/'LOCK.json').exists()
        d,l,x,y,u,n=readdev()
        ix=np.arange(n,len(y),7)
        data,info=predict(x[ix],y[ix],u[ix],True)
        analyse(data,DEV/'dry',True)
        dump(DEV/'dry_run.json',dict(info,**{'pass':True,'split':'validation'}))
        print(info);return
    if sys.argv[1:] != ['--official']:raise SystemExit('Specify --dry or --official')
    lock=verify()
    official=ROOT/'official';official.mkdir(exist_ok=True)
    receipt=official/'access.json'
    if not receipt.exists():
        assert not (official/'test.parquet').exists()
        t=now();assert t>lock['locked_utc']
        dump(receipt,dict(locked=lock['locked_utc'],lock_sha256=sha(ROOT/'LOCK.json'),retrieval_started=t,url=BASE+'test-00000-of-00001.parquet'))
    assert json.loads(receipt.read_text())['lock_sha256']==sha(ROOT/'LOCK.json')
    path=official/'test.parquet'
    get(BASE+'test-00000-of-00001.parquet',path)
    raw=load_rows(path)
    seen=set(k for f in ('train','validation') for k,_,_ in load_rows(IN/(f+'.parquet')))
    rows,why=clean(raw,seen)
    assert len(raw)==4500 and len(rows)>0 and not (seen&{r[0] for r in rows})
    dump(official/'eligibility.json',dict(sha256=sha(path),raw_in_scope=len(raw),retained=len(rows),excluded=why))
    print(len(rows),why,flush=True)
    feats=official/'features.npz'
    if not feats.exists():
        enc=encode(rows,feats);dump(official/'encoder.json',enc)
    assert json.loads((official/'encoder.json').read_text())==json.loads((DEV/'encoder.json').read_text())
    f=np.load(feats)
    assert list(f['uid'])==[r[0] for r in rows] and list(f['label'])==[r[2] for r in rows]
    labels=readdev()[1];assert set(f['label'])==set(labels)
    result=official/'decisions.npz'
    if not result.exists():
        data,info=predict(np.column_stack([f['x'],np.ones(len(rows))]),np.searchsorted(labels,f['label']),f['uid'])
        np.savez_compressed(result,**data);dump(official/'verification.json',info)
    verify()
    with np.load(result) as f:analyse(dict(f),official)
    print('Official evaluation complete',now())
if __name__=='__main__':main()

