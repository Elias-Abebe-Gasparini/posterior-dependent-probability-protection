"""Reproduce the finite-menu checks and the two routing comparisons without network access."""
from pathlib import Path
import argparse, csv, hashlib, json, os, shutil, subprocess, sys, tempfile
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    # Match the locked evaluator before NumPy initialises its BLAS library.
    os.environ[name]='2'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
REPO=HERE.parent
C=HERE/'03_clinc150'
O=C/'official'
sys.path.insert(0,str(C))
import numpy as np
from report import analyse
from ties import write_counts, reconcile
def sha(f):
    with f.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()
def obj(f):
    return json.loads(f.read_text(encoding='utf-8'))
def check(x,message):
    if not x:
        raise ValueError(message)
def verify_integrity():
    records=(REPO/'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    for line in records:
        digest,name=line.split('  ',1)
        check(sha(REPO/name)==digest,name)
    lock=obj(C/'LOCK.json')
    receipt=obj(O/'access.json')
    check(sha(C/'LOCK.json')==receipt['lock_sha256']==(C/'LOCK.sha256').read_text().split()[0],'lock')
    check(lock['locked_utc']==receipt['locked']<receipt['retrieval_started'],'access order')
    absent={'inputs/train.parquet','inputs/validation.parquet'}
    for item,digest in lock['hashes'].items():
        if item not in absent:
            check(sha(C/item)==digest,item)
    check(sha(O/'decisions.npz')==obj(O/'audit.json')['decision_sha256'],'decision hash')
    print(f"{len(records)} release checksums verified. {len(lock['hashes'])-2} of 19 locked files checked offline. Two upstream splits excluded.",flush=True)
def compare(a,b,name):
    if isinstance(a,dict):
        check(a.keys()==b.keys(),name)
        for k in a:compare(a[k],b[k],name+'/'+k)
    elif a!=b:
        try: equal=np.isclose(float(a),float(b),rtol=1e-8,atol=1e-9)
        except (ValueError,TypeError): equal=False
        check(equal,(name,a,b))
def table(a,b):
    def read(f):
        with f.open(encoding='utf-8',newline='') as h:return list(csv.DictReader(h))
    u,v=read(a),read(b)
    check(len(u)==len(v),a.name)
    for i,(l,r) in enumerate(zip(u,v)):
        compare(l,r,a.name+'/'+str(i))
    print(a.name,len(u),'rows verified',flush=True)
def test_scripts(tmp):
    th=HERE/'01_theory'
    bank=HERE/'02_banking77'
    for f in [th/'check.py',bank/'operating.py']:
        shutil.copyfile(f,tmp/f.name)
    def run(*args):
        p=subprocess.run([sys.executable,'-B',*args],cwd=tmp,capture_output=True)
        if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace'))
    run('check.py')
    original=obj(th/'checks.json')
    got=obj(tmp/'checks.json')
    for key in ['contexts','active_contexts','optimisations','menu_checks']:
        check(got[key]==original[key],key)
    print(got,flush=True)
    paired=REPO/'banking77/2026-12-15_banking77_confirmation/results/paired_predictions.csv.gz'
    run('operating.py',str(paired))
    for f in ['accuracy_by_mix.csv','counts.csv','crossovers.csv']:table(bank/f,tmp/f)
def repeat(data):
    from evaluate import predict
    with np.load(O/'features.npz',allow_pickle=False) as t:
        y=np.searchsorted(data['labels'],t['label'])
        new,info=predict(np.column_stack([t['x'],np.ones(len(y))]),y,t['uid'])
    for k in data:
        if k in ('nll','ratio'):
            np.testing.assert_allclose(data[k],new[k],rtol=1e-6,atol=1e-8,err_msg=k)
        else:np.testing.assert_array_equal(data[k],new[k],err_msg=k)
    check(info['checks']==obj(O/'verification.json')['checks'],'independent prediction count')
    print('Cached-feature replay verified',info,flush=True)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predict',action='store_true',help='recompute CLINC150 predictions from the fitted heads and embeddings')
    args=parser.parse_args()
    if not __debug__:raise SystemExit('Run Python without -O so the original checks remain enabled.')
    verify_integrity()
    with tempfile.TemporaryDirectory() as d:
        out=Path(d)
        test_scripts(out)
        with np.load(O/'decisions.npz',allow_pickle=False) as a:
            data=dict(a)
        if args.predict:repeat(data)
        analyse(data,out)
        for f in ['policies.csv','contrasts.csv','traffic.csv','domain_seed.csv']:table(O/f,out/f)
        # A floating-point subtraction can assign a sign to an exact tie.
        # Recount all signs in integer units before comparing this diagnostic.
        counts=write_counts(data,out/'exact_crossings.csv')
        table(HERE/'exact_crossings.csv',out/'exact_crossings.csv')
        def cross(f):
            with f.open(newline='') as h: rows=list(csv.DictReader(h))
            reconcile(rows,counts)
            for row in rows:del row['opposite_sign_replicates']
            return rows
        left,right=cross(O/'crossings.csv'),cross(out/'crossings.csv')
        check(len(left)==len(right)==len(counts),'crossing rows')
        for i,(l,r) in enumerate(zip(left,right)):compare(l,r,'crossing/'+str(i))
        compare(obj(O/'decision.json'),obj(out/'decision.json'),'ordered tests')
    print('All checks passed. The published files were left unchanged.')
if __name__=='__main__':main()

