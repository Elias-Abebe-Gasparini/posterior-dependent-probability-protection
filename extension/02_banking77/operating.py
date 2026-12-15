"""Retrospective pooled reweighting, conditional on the published BANKING77 fits."""
import os
for k in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]: os.environ[k]="1"
import csv,gzip,hashlib,json,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
src=Path(sys.argv[1]) if len(sys.argv)>1 else root.parents[1]/'banking77/2026-12-15_banking77_confirmation/results/paired_predictions.csv.gz'
arms=['ordinary','dynamic','fixed','frozen']
with gzip.open(src,'rt') as f:raw=[r for r in csv.DictReader(f) if r['alignment']=='matched_strength']
def write(name,rows):
    with (root/name).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
curves=[];cross=[];counts=[];summ=[]
for load in ('primary_75','natural','stress_100'):
    rows=[r for r in raw if r['workload']==load]
    ids={x:i for i,x in enumerate(sorted(set(r['uid'] for r in rows)))}
    assert len(ids)==3072 and len(rows)==len(set((r['uid'],r['family']) for r in rows))==9216
    c=np.zeros((len(ids),2,5))
    for r in rows:c[ids[r['uid']],int(r['inside'])]+=np.r_[[int(r[n+'_correct']) for n in arms],1]
    obs=c.sum(0);assert np.array_equal(obs[:,-1],[8376,840])
    if load=='primary_75':assert obs[:,:-1].tolist()==[[7484,7501,7533,7583],[756,756,751,736]]
    for j,k in enumerate(arms):
        counts.append(dict(workload=load,method=k,outside_correct=int(obs[0,j]),outside_total=8376,inside_correct=int(obs[1,j]),inside_total=840,correct_total=int(obs[:,j].sum()),total=9216,misroutes=sum(int(r[k+'_into_S']) for r in rows if r['inside']=="0")))
    acc=obs[:,:4]/obs[:,4,None]; gen=np.random.default_rng(952072)
    boot=np.vstack([c[gen.integers(len(ids),size=(100,len(ids)))].sum(1) for _ in range(50)])
    br=boot[:,:,:4]/boot[:,:,4,None]
    for j,k in enumerate(arms):
        if j==1:continue
        d=acc[:,1]-acc[:,j]; b=br[:,:,1]-br[:,:,j]
        val=-d[0]/(d[1]-d[0]) if d[0]*d[1]<0 else None
        cross.append(dict(workload=load,comparator=k,crossover=val,outside_diff_pp=100*d[0],inside_diff_pp=100*d[1],resamples_with_interior_crossing=int((b[:,0]*b[:,1]<0).sum())))
        for t in range(101):
            x=t/100; diff=100*((1-x)*d[0]+x*d[1]); lo,hi=np.percentile(100*((1-x)*b[:,0]+x*b[:,1]),[2.5,97.5])
            curves.append(dict(workload=load,comparator=k,inside_share=x,dynamic_pct=100*((1-x)*acc[0,1]+x*acc[1,1]),comparator_pct=100*((1-x)*acc[0,j]+x*acc[1,j]),difference_pp=diff,lo=lo,hi=hi))
            if load=='primary_75' and j==2 and t in (10,25,50,75,100):summ.append(f"| {t}% | {diff:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
write('accuracy_by_mix.csv',curves);write('crossovers.csv',cross);write('counts.csv',counts)
report="""# When does the dynamic floor improve exact routing?

This is a retrospective standardisation of the official BANKING77 matched-strength predictions. The input file SHA-256 is """+hashlib.sha256(src.read_bytes()).hexdigest()+""". The 3,072 eligible requests each enter three scenarios. The feedback history is held fixed at 12 of 16 requests from the adapted family for the main contrast. The variable x is the hypothetical share of *subsequent* in-family requests. No new histories, predictions or test cases are generated.

For exact accuracy the pooled dynamic-minus-fixed difference is

    D(x) = x (756 - 751)/840 + (1 - x) (7501 - 7533)/8376.

There are five additional exact in-family successes and 32 fewer exact outside successes. At the observed evaluation mix, dynamic thus gives 8,257 correct vs 8,284 for fixed and 8,319 for the frozen reference out of 9,216. The dynamic floor improves on ordinary mixing (8,240). The estimated zero of D is 0.390925. This exploratory crossing is specific to the pooled case mix within each stratum. It is neither a decision rule nor a validated traffic threshold. The original 9.1% reduction concerns a different endpoint and comparator, namely outside-to-adapted misroutes versus ordinary mixing (232 to 211).

| In-family share | Dynamic minus fixed, percentage points | Paired 95% interval |
|---|---:|---:|
"""+"\n".join(summ)+"""

The 5,000 percentile resamples draw whole request IDs jointly across all three families and policies (seed 952072). These are pointwise intervals conditional on the fitted heads and histories. The same seed gives corresponding resamples for secondary feedback conditions. No threshold interval is reported because some resamples have no interior crossing. The family-weighted primary BANKING77 outcome remains unchanged. Reweighting assumes case mix within each stratum remains fixed and cannot establish performance under a change in chronological feedback.

Run python operating.py in this folder, or supply the path to the public paired_predictions.csv.gz as the first argument. NumPy is required. The csv files include all three feedback conditions and comparisons against ordinary, fixed and frozen predictions.
"""
(root/"RESULTS.md").write_text(report,encoding="utf-8")
print(cross[:3],summ)
