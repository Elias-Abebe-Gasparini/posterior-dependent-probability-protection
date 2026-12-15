from prepare import *
from datetime import datetime,timezone
def now():return datetime.now(timezone.utc).isoformat()
def files():
    return [ROOT/f for f in ['PROTOCOL.md','prepare.py','learner.py','seal.py','evaluate.py','report.py','inputs/domains.json','inputs/train.parquet','inputs/validation.parquet','development/features.npz','development/splits.json','development/encoder.json','development/fit.json','development/selection.csv','development/runtime.json','development/fit15001.npz','development/fit15002.npz','development/fit15003.npz','development/dry_run.json']]
def verify():
    obj=json.loads((ROOT/'LOCK.json').read_text())
    assert sha(ROOT/'LOCK.json')==(ROOT/'LOCK.sha256').read_text().split()[0]
    assert obj['hashes']=={f.relative_to(ROOT).as_posix():sha(f) for f in files()}
    return obj
if __name__=='__main__':
    if not (ROOT/'LOCK.json').exists():
        assert not (ROOT/'official').exists() and not (ROOT/'LOCK.sha256').exists()
        assert json.loads((DEV/'dry_run.json').read_text())['pass']
        assert len(json.loads((DEV/'fit.json').read_text()))==3
        obj=dict(locked_utc=now(),source_revision=REV,official_files_present=False,hashes={f.relative_to(ROOT).as_posix():sha(f) for f in files()})
        with (ROOT/'LOCK.json').open('x') as out:json.dump(obj,out,indent=2)
        with (ROOT/'LOCK.sha256').open('x') as out:out.write(sha(ROOT/'LOCK.json')+'  LOCK.json\n')
    print(verify()['locked_utc'],sha(ROOT/'LOCK.json'),len(files()),'locked files')

