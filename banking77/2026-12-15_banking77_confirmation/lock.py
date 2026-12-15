"""Run once, before any test access, with the verified pilot installed alongside."""
from common import *
import numpy as np
from run_pilot import histories

def main():
    if (ROOT / "LOCK.json").exists() or INPUT.exists():
        raise FileExistsError("A lock or test input directory is already present")
    OUT.mkdir(exist_ok=True)
    names = ("PROTOCOL.md", "common.py", "lock.py", "confirm.py", "analyse.py", "verify_results.py",
             "results/histories.csv")
    pilot_names = ("SHA256SUMS", "PROTOCOL.md", "inputs/banking77_train.csv", "inputs/embeddings.npz",
                   "inputs/encoder.json", "results/fitted_heads.npz", "results/partitions.csv",
                   "results/fit_summary.json", "run_pilot.py", "prepare_inputs.py", "reference_replay.py",
                   "requirements.txt")
    assets = {name: sha(PILOT / name) for name in pilot_names}
    expected = dict(line.split("  ", 1)[::-1] for line in (PILOT / "SHA256SUMS").read_text().splitlines())
    assert all(assets[name] == expected[name] for name in pilot_names if name != "SHA256SUMS")
    assert assets["results/fitted_heads.npz"] == "86cc3b412b5c56f92bdc29abb5648b18b9c2738308c60c99071f0095d5379cae"
    fit = read_json(PILOT / "results/fit_summary.json")
    parts = read_csv(PILOT / "results/partitions.csv")
    pool = np.array([i for i,r in enumerate(parts) if r["partition"] == "history"])
    assert len(pool) == 999
    rows = []
    for g, family in enumerate(FAMILIES):
        inside = np.array([r["intent"] in fit["families"][family]["support"] for r in parts])
        for li, load in enumerate(LOADS):
            seed = 771500 + 100*g + 10*li + 2
            for k, path in enumerate(histories(pool, inside, load, seed)):
                if load != "natural":
                    assert (inside[path].reshape(2,8).sum(axis=1) == (6 if load == "primary_75" else 8)).all()
                rows.append(dict(family=family, workload=load, history=k, seed=seed,
                                 query_uids=" ".join(parts[i]["uid"] for i in path)))
    write_csv(OUT / "histories.csv", rows)
    files = ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json",
             "vocab.txt", "special_tokens_map.json")
    encoder = {n: sha(SNAPSHOT/n) for n in files if (SNAPSHOT/n).is_file()}
    assert encoder["model.safetensors"] == read_json(PILOT/"inputs/encoder.json")["weights_sha256"]
    assert "tokenizer.json" in encoder and "config.json" in encoder
    lock = dict(locked_utc=utc(), source_url=SOURCE, encoder_revision=REVISION, encoder=encoder,
                development=assets, analysis={n: sha(ROOT/n) for n in names})
    write_json(ROOT/"LOCK.json", lock, exclusive=True)
    with (ROOT/"LOCK.sha256").open("x", encoding="ascii") as f:
        f.write(sha(ROOT/"LOCK.json") + "  LOCK.json\n")
    print("Pre-access lock", check_lock(), lock["locked_utc"], flush=True)

if __name__ == "__main__":
    main()

