"""Training and validation only. The test reader is separate and checks the lock."""
import os,sys,hashlib,unicodedata,time,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
IN=ROOT/'inputs'
DEV=ROOT/'development'
REV='155b9c710419136e17307b80d0a13e68cd46b4ec'
MODEL='sentence-transformers/all-MiniLM-L6-v2'
PIN='c9745ed1d9f207416be6d2e6f8de32d1f16199bf'
BASE=f'https://huggingface.co/datasets/clinc/clinc_oos/resolve/{REV}/plus/'
DOM='https://raw.githubusercontent.com/clinc/oos-eval/master/data/domains.json'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def uid(s):return hashlib.sha256(' '.join(unicodedata.normalize('NFKC',s).casefold().split()).encode()).hexdigest()
def dump(f,obj):Path(f).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
def get(url,path):
    import requests
    if path.exists():return
    for attempt in range(3):
        try:
            r=requests.get(url,timeout=60);r.raise_for_status()
            assert r.content and (path.suffix!='.parquet' or (r.content[:4]==b'PAR1' and r.content[-4:]==b'PAR1'))
            path.write_bytes(r.content);return
        except Exception as e:
            if attempt==2:raise
            time.sleep(2)
def load_rows(path):
    import pyarrow.parquet as pq
    t=pq.read_table(path)
    names=json.loads(t.schema.metadata[b'huggingface'])['info']['features']['intent']['names']
    rows=[(uid(s),s,names[k]) for s,k in zip(t['text'].to_pylist(),t['intent'].to_pylist()) if names[k]!='oos']
    return rows
def clean(rows,exclude):
    by={}
    for k,s,y in rows:by.setdefault(k,[]).append((s,y))
    use=[];reasons=dict(overlap=0,ambiguous=0,duplicate=0)
    for k,items in by.items():
        if k in exclude:reasons['overlap']+=len(items)
        elif len(set(y for s,y in items))>1:reasons['ambiguous']+=len(items)
        else:
            reasons['duplicate']+=len(items)-1
            use.append((k,*items[0]))
    return use,reasons
def encode(rows,dest):
    import torch,transformers
    from transformers import AutoModel,AutoTokenizer
    torch.set_num_threads(3)
    cache=Path(os.environ.get("CLINC_ENCODER",Path.home()/".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots"/PIN))
    tok=AutoTokenizer.from_pretrained(cache,local_files_only=True)
    model=AutoModel.from_pretrained(cache,local_files_only=True).eval()
    order=np.argsort([len(r[1]) for r in rows],kind='stable')
    x=np.empty((len(rows),384),dtype=np.float32)
    with torch.inference_mode():
        for start in range(0,len(order),64):
            idx=order[start:start+64]; b=tok([rows[i][1] for i in idx],padding=True,truncation=True,max_length=128,return_tensors='pt')
            h=model(**b).last_hidden_state; mask=b['attention_mask'].unsqueeze(-1)
            x[idx]=torch.nn.functional.normalize((h*mask).sum(1)/mask.sum(1),dim=1).cpu().numpy()
            if start%2048==0:print("Embedded",start+len(idx),"/",len(rows),flush=True)
    assert np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-5)
    np.savez_compressed(dest,x=x,uid=np.array([r[0] for r in rows]),label=np.array([r[2] for r in rows]))
    return dict(model=MODEL,revision=PIN,weights=sha(cache/'model.safetensors'),torch=torch.__version__,transformers=transformers.__version__,numpy=np.__version__,tokenizer_files={f.name:sha(f) for f in cache.iterdir() if f.name in ['tokenizer.json','tokenizer_config.json','special_tokens_map.json','config.json','vocab.txt']})
def main():
    IN.mkdir(exist_ok=True);DEV.mkdir(exist_ok=True)
    assert not (ROOT/'LOCK.json').exists()
    get(DOM,IN/'domains.json')
    b=(IN/'domains.json').read_bytes()
    assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()=='60a74358e52060e60b6128ae4efe679e9d6ba69c'
    domains=json.loads(b);print('Domains',[(k,len(v)) for k,v in domains.items()],flush=True)
    expected=set(sum(domains.values(),[]));assert len(expected)==150 and len(domains)==10
    records=[];seen=set();meta={}
    for split in ['train','validation']:
        path=IN/(split+'.parquet');get(BASE+split+'-00000-of-00001.parquet',path)
        raw=load_rows(path)
        print(split,len(raw),set(r[2] for r in raw)-expected,expected-set(r[2] for r in raw),flush=True)
        assert set(r[2] for r in raw)==expected
        rows,why=clean(raw,seen);seen.update(k for k,_,_ in raw)
        records.extend(rows);meta[split]=dict(n=len(rows),excluded=why,sha256=sha(path))
    print(meta,flush=True)
    dump(DEV/'splits.json',meta)
    enc=encode(records,DEV/'features.npz')
    dump(DEV/'encoder.json',enc);print('Development features ready',flush=True)
if __name__=='__main__':main()

