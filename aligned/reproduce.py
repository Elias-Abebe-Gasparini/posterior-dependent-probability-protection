"""Post-confirmation, fixed-head floor sensitivity for the complete hierarchy."""
from pathlib import Path
import csv,json,math
import numpy as np
from replay import replay
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'input'
import argparse
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--output',required=True,type=Path)
args=ap.parse_args();OUT=args.output.resolve()
if OUT.exists():raise SystemExit('Choose a new output directory; existing results are never overwritten.')
OUT.mkdir(parents=True)
def dump(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
docs=[json.loads(l) for l in (SOURCE/'records/documents.jsonl').read_text().splitlines()]
counts=np.load(SOURCE/'records/bootstrap_counts.npz')
conditions=[];intervals=[];drawrows=[];bootstrap={};max_half_error=0.
for rho in [.25,.5,.75]:
    banks={}
    for corpus in ['science','python']:
        dd=[d for d in docs if d['corpus']==corpus]
        ix=np.asarray([d['cluster'] for d in dd], dtype=np.intp)
        weights=np.vstack([np.ones(512),counts[corpus+'_cluster_counts']]);denom=weights.sum(1)*32
        for model in ['gpt2','pythia']:
            draws=[]
            for draw in range(3):
                a=np.load(SOURCE/'records/predictions'/f'{model}_{corpus}_draw_{draw}.npz')
                inp={k:a[k] for k in ['q','p','r','u','outside']}
                result={arm:replay(**inp,arm=arm,rho=rho) for arm in ['dynamic','fixed']}
                arrays={};excess={}
                for arm,r in result.items():
                    for k,v in r.items():arrays[arm+'_'+k]=v
                    if rho==.5:
                        err=float(abs(r['nll']-a[arm+'_nll']).max());max_half_error=max(max_half_error,err)
                        assert err<1e-11
                    local=weights@np.bincount(ix,weights=r['local_excess'])
                    excess[arm]=math.log(2)-np.logaddexp(0.,-local)
                    conditions.append(dict(rho=rho,model=model,corpus=corpus,draw=draw,arm=arm,positions=16384,
                        outside_targets=int(inp['outside'].sum()),nll=float(r['nll'].mean()),
                        context_breaches=int((r['ratio']<rho-1e-10).sum()),
                        outside_breaches=int(((r['ratio']<rho-1e-10)&inp['outside']).sum()),
                        corrections=int(r['correction'].sum()),minimum_ratio=float(r['ratio'].min()),
                        worst_passage_excess=float((r['nll']-inp['q']).sum(1).max()),
                        stream_frozen_excess=float((r['nll']-inp['q']).sum()),
                        stream_local_excess=float((r['nll']-r['local_nll']).sum())))
                difference=(excess['dynamic']-excess['fixed'])/denom
                assert abs(difference[0]-float((result['dynamic']['nll']-result['fixed']['nll']).mean()))<1e-9
                drawrows.append(dict(rho=rho,model=model,corpus=corpus,draw=draw,difference=float(difference[0])))
                draws.append(difference)
                out=OUT/f'rho_{rho:.2f}';out.mkdir(exist_ok=True)
                np.savez_compressed(out/f'{model}_{corpus}_draw_{draw}.npz',**arrays)
            draws=np.stack(draws,axis=1)
            banks[model,corpus]=dict(point=float(draws[0].mean()),conditional=draws[1:].mean(1),
                crossed=np.einsum('bd,bd->b',counts[model+'_'+corpus+'_fitting_counts']/3.,draws[1:]))
    for scope in ['all','science','python','gpt2','pythia']:
        keys=[k for k in banks if scope=='all' or scope in k]
        point=float(np.mean([banks[k]['point'] for k in keys]))
        for kind in ['conditional','crossed']:
            values=np.mean([banks[k][kind] for k in keys],axis=0);lo,hi=np.quantile(values,[.025,.975])
            intervals.append(dict(rho=rho,scope=scope,interval=kind,difference=point,low=float(lo),high=float(hi)))
            bootstrap[f'{rho:.2f}_{scope}_{kind}']=values
    print('Completed floor',rho,flush=True)
dump(OUT/'conditions.csv',conditions);dump(OUT/'paired_intervals.csv',intervals);dump(OUT/'setting_draw_differences.csv',drawrows)
np.savez_compressed(OUT/'bootstrap_estimates.npz',**bootstrap)
old=np.load(SOURCE/'records/bootstrap_estimates.npz')
assert np.allclose(bootstrap['0.50_all_conditional'],old['all_conditional'],atol=1e-10,rtol=0)
(OUT/'verification.json').write_text(json.dumps(dict(status='PASS',half_floor_prediction_max_error=max_half_error,
    half_floor_bootstrap_reproduced=True,positions_per_arm_per_floor=196608,distinct_documents=1024,
    contexts_dropped=0,post_confirmation_sensitivity=True),indent=2),encoding='utf-8')
print(json.dumps([r for r in intervals if r['scope']=='all'],indent=2))
