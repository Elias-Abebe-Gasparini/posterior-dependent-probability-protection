"""Produce frozen, L2-normalised sentence representations for the pinned training CSV only."""
import csv
import hashlib
import json
import os
import sys
import time
import unicodedata
from pathlib import Path
import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
TRAIN_SHA = "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b"
TRAIN_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/9d081458ff52e53cf7e848f414e6e9344e4e6696/banking_data/train.csv"

def read_train(root):
    csv_file=root/"inputs/banking77_train.csv"
    if not csv_file.is_file():
        from urllib.request import urlopen
        csv_file.parent.mkdir(parents=True,exist_ok=True)
        data=urlopen(TRAIN_URL, timeout=60).read()
        assert hashlib.sha256(data).hexdigest()==TRAIN_SHA
        csv_file.write_bytes(data)
    assert hashlib.sha256(csv_file.read_bytes()).hexdigest()==TRAIN_SHA
    rows={}
    with csv_file.open(encoding="utf-8-sig",newline="") as stream:
        for record in csv.DictReader(stream):
            text=record["text"]
            norm=" ".join(unicodedata.normalize("NFKC",text).casefold().split())
            uid=hashlib.sha256(norm.encode()).hexdigest()
            if uid in rows:
                assert rows[uid][1]==record["category"]
            else:
                rows[uid]=(text,record["category"])
    assert len(rows)==9999
    return rows

def encode(root):
    import torch, transformers
    from transformers import AutoModel,AutoTokenizer
    from huggingface_hub import snapshot_download
    torch.set_num_threads(3)
    cache=os.environ.get("BANKING77_ENCODER")
    if not cache:
        local=Path.home()/".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots"/REVISION
        cache=str(local) if (local/"model.safetensors").exists() else snapshot_download(MODEL,revision=REVISION,allow_patterns=["config.json","model.safetensors","tokenizer*.json","special_tokens_map.json","vocab.txt"])
    toks=AutoTokenizer.from_pretrained(cache,local_files_only=True)
    model=AutoModel.from_pretrained(cache,local_files_only=True).eval()
    records=read_train(root)
    texts=[r[0] for r in records.values()]
    order=np.argsort(np.asarray([len(t) for t in texts]),kind="stable")
    all_vectors=np.empty((len(texts),384),dtype="float32")
    begin=time.monotonic()
    with torch.inference_mode():
        for start in range(0,len(order),48):
            ids=order[start:start+48]
            batch=toks([texts[i] for i in ids],return_tensors="pt",padding=True,truncation=True,max_length=128)
            encoded=model(**batch).last_hidden_state
            mask=batch["attention_mask"].unsqueeze(-1)
            vectors=torch.nn.functional.normalize((encoded*mask).sum(dim=1)/mask.sum(dim=1),dim=1)
            all_vectors[ids]=vectors.cpu().numpy()
            if start%1920==0:print("Embedded",start+len(ids),"/",len(order),flush=True)
    assert np.isfinite(all_vectors).all() and np.allclose(np.linalg.norm(all_vectors,axis=1),1,atol=1e-5)
    np.savez_compressed(root/"inputs/embeddings.npz",features=all_vectors,uids=np.asarray(list(records)))
    meta=dict(model=MODEL,revision=REVISION,train_sha256=TRAIN_SHA,torch=torch.__version__,transformers=transformers.__version__,numpy=np.__version__,seconds=round(time.monotonic()-begin,1),device="CPU",max_tokens=128,rows=len(texts),python=sys.version,weights_sha256=hashlib.sha256((Path(cache)/"model.safetensors").read_bytes()).hexdigest())
    (root/"inputs/encoder.json").write_text(json.dumps(meta,indent=2))
    print("Saved frozen features",flush=True)

if __name__=="__main__":
    encode(Path(__file__).resolve().parent)
