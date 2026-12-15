"""Verify descriptive bootstrap sign changes with exact counts of correct decisions."""
from pathlib import Path
import csv,os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='2'
import numpy as np
OFFICIAL=Path(__file__).resolve().parent/'03_clinc150/official'
def sign_counts(data):
    truth=data['truth']
    n=len(truth)
    inside=data['mask'][:,truth]
    correct=data['pred']==truth
    diffs=[]
    keys=[]
    for a,alignment in enumerate(data['alignments']):
        for h,workload in enumerate(data['loads']):
            for j,arm in enumerate(data['arms']):
                if arm=='dynamic':continue
                keys.append((str(alignment),str(workload),str(arm)))
                d=correct[a,h,:,:,3].astype('int16')-correct[a,h,:,:,j]
                diffs.extend([(d*inside).sum((0,1)),(d*~inside).sum((0,1))])
    # Each entry is an integer count. Products and all partial sums are
    # integers bounded by 27*n, hence exactly representable in binary64.
    x=np.ascontiguousarray(diffs,dtype='float64').T
    rng=np.random.default_rng(150770)
    strict=np.zeros(len(keys),dtype='int64')
    tied=np.zeros_like(strict)
    for k in range(50):
        ii=rng.integers(n,size=(100,n))
        freq=np.bincount((ii+n*np.arange(100)[:,None]).ravel(),minlength=100*n).reshape(100,n)
        z=(freq@x).reshape(100,len(keys),2)
        assert np.all(z==np.rint(z))
        signs=z[:,:,0]*z[:,:,1]
        strict+=(signs<0).sum(axis=0)
        tied+=(signs==0).sum(axis=0)
    return {key:(int(a),int(b)) for key,a,b in zip(keys,strict,tied)}
def reconcile(records,counts):
    for line in records:
        key=tuple(line[k] for k in ('alignment','workload','comparator'))
        strict,tied=counts[key]
        reported=int(line['opposite_sign_replicates'])
        if not strict<=reported<=strict+tied:
            raise ValueError((key,strict,tied,reported))
def write_counts(data,out):
    counts=sign_counts(data)
    with (OFFICIAL/'crossings.csv').open(newline='') as f: rows=list(csv.DictReader(f))
    reconcile(rows,counts)
    with out.open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(['alignment','workload','comparator','strict_crossings','ties_at_either_endpoint','original_floating_count','resamples'])
        for line in rows:
            key=tuple(line[k] for k in ('alignment','workload','comparator'))
            writer.writerow([*key,*counts[key],line['opposite_sign_replicates'],line['resamples']])
    return counts
if __name__=='__main__':
    with np.load(OFFICIAL/'decisions.npz') as data:
        write_counts(data,Path(__file__).with_name('exact_crossings.csv'))

