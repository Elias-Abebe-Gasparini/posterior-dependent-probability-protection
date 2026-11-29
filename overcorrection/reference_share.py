"""Divide the fixed-only stratum by whether the frozen branch alone meets the floor."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--analysis", type=Path, required=True, help="Path to the validated mechanism analyze.py")
parser.add_argument("--repository", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
spec = importlib.util.spec_from_file_location("mechanism", args.analysis.resolve(strict=True))
mechanism = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mechanism)
mechanism.check_inputs(args.repository)
replay = mechanism.load_replay(args.repository)
parts = {}
for source in (args.repository / "aligned/input/records/predictions").glob("*.npz"):
    with np.load(source, allow_pickle=False) as saved:
        inp = {k: saved[k] for k in ("q", "p", "r", "u", "outside")}
    hist = replay(**inp, arm="dynamic", rho=0.5)
    w, v = hist["w"], hist["v"]
    c = mechanism.projection_threshold(w)
    chosen = (inp["r"] < 0.5) & (inp["r"] >= c)
    direct = (mechanism.score_policy(inp, w, v, c)["issued"]
              - mechanism.score_policy(inp, w, v, 0.5)["issued"])
    for label, mask in (("reference_alone", chosen & (w <= .5)), ("both_raw_branches", chosen & (w > .5))):
        rec = parts.setdefault(label, {"positions": 0, "outside_targets": 0, "summed_cost": 0.})
        rec["positions"] += int(mask.sum())
        rec["outside_targets"] += int(inp["outside"][mask].sum())
        rec["summed_cost"] += float(direct[mask].sum())
for rec in parts.values():
    rec["fraction_fixed_only"] = rec["positions"]/20681
    rec["conditional_issued_cost"] = rec["summed_cost"]/rec["positions"]
    rec["contribution_per_panel_position"] = rec["summed_cost"]/196608
if sum(v["positions"] for v in parts.values()) != 20681:
    raise ValueError("Split does not match fixed-only stratum.")
if not np.isclose(sum(v["contribution_per_panel_position"] for v in parts.values()), .0003125014889488815, rtol=0, atol=1e-14):
    raise ValueError("Costs do not recover fixed-only result.")
with args.output.open("x", encoding="utf-8") as stream:
    stream.write(json.dumps(parts, indent=2)+"\n")
print(json.dumps(parts, indent=2))
