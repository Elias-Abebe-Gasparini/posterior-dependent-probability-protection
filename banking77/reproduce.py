"""Check BANKING77 routing contrasts offline, or prepare a working copy for full replay."""
import argparse
import csv
import gzip
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DEV = "2026-12-15_banking77_development"
CONF = "2026-12-15_banking77_confirmation"

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def validate_published():
    manifest = ROOT.parent / "SHA256SUMS"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        if name.startswith("banking77/") and digest(ROOT.parent / name) != expected:
            raise ValueError(f"Checksum mismatch: {name}")

def check_tables():
    import numpy as np
    import pandas as pd
    results = ROOT/CONF/"results"
    predictions = pd.read_csv(results/"paired_predictions.csv.gz")
    summary = pd.read_csv(results/"paired_summary.csv")
    families = ("card_payments","cash_withdrawals","transfers")
    all_ids = sorted(predictions.uid.unique())
    eligible = pd.read_csv(results/"eligibility.csv")
    assert set(eligible.loc[eligible.disposition=="eligible","uid"]) == set(all_ids)
    assert len(predictions)==len(all_ids)*18 and len(summary)==24
    assert not predictions.duplicated(["uid","family","workload","alignment"]).any()
    fits = json.loads((ROOT/DEV/"results/fit_summary.json").read_text())["families"]
    components = []
    for row in summary.itertuples():
        condition = predictions[(predictions.workload==row.workload) & (predictions.alignment==row.alignment)]
        family_sums = []
        for fam in families:
            f = condition[condition.family==fam].set_index("uid").loc[all_ids]
            support = fits[fam]["support"]
            outside = ~f.truth.isin(support)
            before = f[row.baseline+"_prediction"]
            after = f[row.arm+"_prediction"]
            net = (before.isin(support).astype(int) - after.isin(support).astype(int))*outside
            correct_change = ((after==f.truth).astype(int)-(before==f.truth).astype(int))*(~outside)
            family_sums.append(np.column_stack([outside,net,~outside,correct_change]))
        cell = np.stack(family_sums,axis=1)
        totals = cell.sum(axis=0)
        assert np.isclose(np.mean(1000*totals[:,1]/totals[:,0]),row.net_per_1000)
        assert np.isclose(np.mean(100*totals[:,3]/totals[:,2]),row.inside_delta_pp)
        assert np.sum(cell[:,:,1]==1)==row.prevented and np.sum(cell[:,:,1]==-1)==row.introduced
        assert np.any(cell[:,:,1]!=0,axis=1).sum()==row.distinct_outside_switches
        components.append(cell)
    rng = np.random.default_rng(952072)
    matrix = np.stack(components,axis=1).reshape(len(all_ids),-1).astype(float)
    route, acc = [], []
    for _ in range(100):
        sample = rng.integers(len(all_ids),size=(50,len(all_ids)))
        weight = np.asarray([np.bincount(r,minlength=len(all_ids)) for r in sample],dtype=float)
        summed = (weight @ matrix).reshape(50,len(summary),3,4)
        route.extend((1000*summed[:,:,:,1]/summed[:,:,:,0]).mean(axis=2))
        acc.extend((100*summed[:,:,:,3]/summed[:,:,:,2]).mean(axis=2))
    for metric, series in (("net",route),("inside",acc)):
        interval = np.percentile(series,[2.5,97.5],axis=0)
        np.testing.assert_allclose(interval.T,summary[[metric+"_low",metric+"_high"]],atol=1e-10)
    primary=summary[(summary.workload=="primary_75")&(summary.arm=="dynamic")&(summary.baseline=="ordinary")]
    print(primary[["alignment","outside_n","prevented","introduced","net_per_1000","net_low","net_high"]].to_string(index=False))
    print("Verified 24 paired contrasts and both intervals for each, using 5,000 joint query resamples.")

def prepare(destination):
    destination.mkdir(parents=True,exist_ok=False)
    for name in (DEV,CONF):
        shutil.copytree(ROOT/name,destination/name)
    dev, conf = destination/DEV, destination/CONF
    receipt = json.loads((conf/"inputs/retrieval.json").read_text())
    source = json.loads((dev/"inputs/source.json").read_text())
    lock = json.loads((conf/"LOCK.json").read_text())
    files=[(dev/"inputs/banking77_train.csv",source["url"],lock["development"]["inputs/banking77_train.csv"]),
           (conf/"inputs/banking77_test.csv",receipt["source_url"],receipt["sha256"])]
    for filename,url,sha in files:
        with urlopen(url, timeout=90) as response:
            data=response.read()
        if hashlib.sha256(data).hexdigest()!=sha:
            raise ValueError(f"Upstream bytes differ: {url}")
        filename.write_bytes(data)
    compressed=conf/"results/paired_predictions.csv.gz"
    output=conf/"results/paired_predictions.csv"
    with gzip.open(compressed,"rb") as src, output.open("wb") as target:
        shutil.copyfileobj(src,target)
    archived={line.split("  ",1)[1]:line.split("  ",1)[0] for line in (conf/"SHA256SUMS").read_text().splitlines()}
    assert digest(output)==archived["results/paired_predictions.csv"]
    print(f"Prepared {destination.resolve()}. See the guide for the encoder and replay commands.")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",type=Path,metavar="NEW_DIRECTORY",help="Restore official source CSVs from PolyAI into a fresh copy for a full replay.")
    args=parser.parse_args()
    validate_published()
    if args.prepare:
        prepare(args.prepare)
    else:
        check_tables()

