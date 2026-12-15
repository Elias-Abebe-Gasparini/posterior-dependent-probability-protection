from learner import *
def analyse(data,folder,dry=False):
    folder.mkdir(exist_ok=True)
    truth=data['truth'];mask=data['mask'];pred=data['pred']
    n=len(truth);s=len(data['seeds']);g=len(mask);K=len(ARMS)
    inside=mask[:,truth];assert np.all(inside.sum(0)==1) and g==10
    assert np.array_equal(data['arms'],np.asarray(ARMS))
    rng=np.random.default_rng(150770)
    B=100 if dry else 5000
    freq=np.zeros((B,n),dtype=np.float64)
    for start in range(0,B,100):
        ii=rng.integers(n,size=(100,n))
        freq[start:start+100]=np.bincount((ii+n*np.arange(100)[:,None]).ravel(),minlength=100*n).reshape(100,n)
    freq/=n
    summary=[];contrasts=[];curves=[];by=[];cross=[];decision={}
    def interval(vals):return tuple(float(z) for z in np.percentile(vals,[2.5,97.5]))
    for a,align in enumerate(data['alignments']):
        for h,work in enumerate(data['loads']):
            ctx=dict(alignment=str(align),workload=str(work));p=pred[a,h];correct=p==truth
            is_in=inside[None,:,None,:]
            mis=mask[np.arange(g)[None,:,None,None],p]&~is_in
            # One in-domain and nine outside-domain scores per request per seed.
            parts=np.stack([(correct&is_in).sum((0,1))/s,(correct&~is_in).sum((0,1))/(9*s),mis.sum((0,1))/(9*s)])
            obs=parts.mean(-1)
            boots=(freq@parts.reshape(3*K,n).T).reshape(B,3,K)
            for k,arm in enumerate(ARMS):
                ratio=data['ratio'][a,h,:,:,k,:]
                nr=int((ratio<RHO-1e-10).sum())
                if arm!='ordinary':assert nr==0
                summary.append(dict(**ctx,method=arm,requests=n,seeds=s,in_n=s*n,out_n=9*s*n,misroutes=int(mis[:,:,k].sum()),inside_correct=int((correct[:,:,k]&inside).sum()),outside_correct=int((correct[:,:,k]&~inside).sum()),inside_pct=100*obs[0,k],outside_pct=100*obs[1,k],observed_pct=100*correct[:,:,k].mean(),average_nll=float(data['nll'][a,h,:,:,k,:].mean()),interventions=int(data['act'][a,h,:,:,k,:].sum()),min_ratio=ratio.min(),floor_breaches=nr))
                for i,seed in enumerate(data['seeds']):
                    for j,domain in enumerate(data['domains']):
                        within=inside[j];good=correct[i,j,k]
                        by.append(dict(**ctx,seed=seed,domain=domain,method=arm,in_n=int(within.sum()),out_n=int((~within).sum()),in_correct=int(good[within].sum()),out_correct=int(good[~within].sum()),misroutes=int(mis[i,j,k].sum()),min_ratio=float(ratio[i,j].min()),nll=float(data['nll'][a,h,i,j,k].mean())))
            D=ARMS.index('dynamic')
            for k,arm in enumerate(ARMS):
                if k==D:continue
                ctx2=dict(**ctx,comparator=arm)
                d=obs[:,D]-obs[:,k];samples=boots[:,:,D]-boots[:,:,k]
                rescued=mis[:,:,k]&~mis[:,:,D];added=mis[:,:,D]&~mis[:,:,k]
                lo,hi=interval(-1000*samples[:,2]);il,ih=interval(100*samples[:,0])
                count=int(mis[:,:,k].sum())
                delta=int(rescued.sum()-added.sum());assert abs(-1000*d[2]-1000*delta/(9*n*s))<1e-9
                item=dict(**ctx2,baseline=count,dynamic=int(mis[:,:,D].sum()),prevented=int(rescued.sum()),introduced=int(added.sum()),distinct_changed=int((rescued|added).any((0,1)).sum()),exact_recoveries=int((rescued&correct[:,:,D]).sum()),lost_exact=int((added&correct[:,:,k]).sum()),improved_domains=int((mis[:,:,k].sum((0,2))>mis[:,:,D].sum((0,2))).sum()),relative_pct=100*delta/count if count else None,per_1000=-1000*d[2],lo=lo,hi=hi,inside_pp=100*d[0],inside_lo=il,inside_hi=ih)
                contrasts.append(item)
                if (a,h,arm)==(0,0,'ordinary'):decision['misroutes']=item
                cross.append(dict(**ctx2,root=float(-d[1]/(d[0]-d[1])) if d[1]*d[0]<0 else None,opposite_sign_replicates=int((samples[:,0]*samples[:,1]<0).sum()),resamples=B))
                for x in (0,.1,.25,.5,.75,1.):
                    est=100*(x*d[0]+(1-x)*d[1]);ll,ul=interval(100*(x*samples[:,0]+(1-x)*samples[:,1]))
                    stat=dict(**ctx2,share=x,dynamic_pct=100*(x*obs[0,D]+(1-x)*obs[1,D]),comparator_pct=100*(x*obs[0,k]+(1-x)*obs[1,k]),difference_pp=est,lo=ll,hi=ul)
                    curves.append(stat)
                    if (a,h,arm,x)==(0,0,'fixed',.75):decision['accuracy']=stat
    decision['routing_pass']=decision['misroutes']['lo']>0
    decision['both_pass']=decision['routing_pass'] and decision['accuracy']['lo']>0
    decision['request_count']=n
    for name,rows in [('policies',summary),('contrasts',contrasts),('traffic',curves),('domain_seed',by),('crossings',cross)]:write(folder/(name+'.csv'),rows)
    dump(folder/'decision.json',decision);print(decision,flush=True)
if __name__=='__main__':
    from seal import verify
    verify()
    with np.load(ROOT/'official/decisions.npz') as data:analyse(dict(data),ROOT/'official')

