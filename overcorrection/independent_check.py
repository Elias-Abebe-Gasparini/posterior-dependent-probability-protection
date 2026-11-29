"""Cross-check the mechanism using passage-parallel log-account arithmetic."""
import csv
import json
import math
import sys
from pathlib import Path
import numpy as np


def logmix(logodds, log_ratio):
    return np.logaddexp(0, logodds + log_ratio) - np.logaddexp(0, logodds)


def specialist(raw, ratio, mass, outside, threshold):
    corrected = np.maximum(ratio, threshold)
    delta = np.zeros_like(raw)
    active = corrected > ratio
    out = active & outside
    ins = active & ~outside
    delta[out] = np.log(corrected[out]) - np.log(ratio[out])
    delta[ins] = np.log1p(-mass[ins] * corrected[ins]) - np.log1p(-mass[ins] * ratio[ins])
    assert np.isfinite(delta).all()
    return raw + delta


def replay(raw, ratio, mass, outside, fixed):
    documents, width = ratio.shape
    local = np.zeros_like(ratio)
    log_local_ratio = np.zeros_like(ratio)
    threshold = np.zeros_like(ratio)
    for j in range(width):
        old = local[:, j]
        # rho=.5. If odds > 1, c(w) = .5(1 - 1/odds); otherwise c(w)=0.
        dynamic_floor = -0.5 * np.expm1(-np.maximum(old, 0))
        threshold[:, j] = 0.5 if fixed else dynamic_floor
        args = [a[:, j] for a in (raw, ratio, mass, outside, threshold)]
        log_specialist = specialist(*args)
        log_local_ratio[:, j] = logmix(old, log_specialist)
        if j+1 < width:
            local[:, j+1] = old + log_specialist
    outer = np.zeros(ratio.size)
    outer[1:] = np.cumsum(log_local_ratio.ravel()[:-1])
    outer = outer.reshape(documents, width)
    return local, outer, logmix(outer, log_local_ratio), threshold


def examine(input_path):
    with np.load(input_path, allow_pickle=False) as rec:
        ratio, mass, outside = (rec[k] for k in ("r", "u", "outside"))
        raw = rec["q"] - rec["p"]
        w, v, log_dyn, c = replay(raw, ratio, mass, outside, False)
        wf, vf, log_fix, _ = replay(raw, ratio, mass, outside, True)
        at_dyn = logmix(v, logmix(w, specialist(raw, ratio, mass, outside, .5)))
        cf = -.5 * np.expm1(-np.maximum(wf, 0))
        at_fix = logmix(vf, logmix(wf, specialist(raw, ratio, mass, outside, cf)))
        if max(np.abs(rec["q"] - log_dyn - rec["dynamic_nll"]).max(),
               np.abs(rec["q"] - log_fix - rec["fixed_nll"]).max()) > 1e-10:
            raise ValueError(f"Failure to recover original causal trajectories from {input_path}")
        avoid = (ratio < .5) & (ratio >= c)
        partial = (ratio < .5) & (ratio < c)
        saving = log_dyn - at_dyn
        if np.any(saving[~outside] < -2e-12) or np.any(saving[outside] > 2e-12):
            raise ValueError("Conditional input/output sign check failed")
        if np.any(abs(saving[ratio >= .5]) > 2e-12):
            raise ValueError("Correction changed a nonbinding prediction")
        row = {"stream": input_path.stem, "N": ratio.size,
               "fixed_actions": int((ratio < .5).sum()),
               "fully_avoidable": int(avoid.sum()), "both_adjust": int(partial.sum()),
               "fully_avoidable_fixed_path": int(((ratio < .5) & (ratio >= cf)).sum()),
               "outside": int(outside.sum()), "outside_avoidable": int((outside & avoid).sum())}
        for k, x in {"full_nats": log_dyn - log_fix, "switched_at_dyn_nats": saving,
                     "switched_at_fix_nats": at_fix - log_fix, "history_at_fixed_rule_nats": at_dyn - log_fix,
                     "avoidable_at_dyn_nats": saving[avoid], "both_at_dyn_nats": saving[partial],
                     "avoidable_inside_nats": saving[avoid & ~outside], "avoidable_outside_nats": saving[avoid & outside],
                     "excess_specialist_mass_avoidable_sum": ((0.5 - ratio) * mass)[avoid]}.items():
            row[k] = float(x.sum())
        return row


if __name__ == "__main__":
    folder, destination = Path(sys.argv[1]), Path(sys.argv[2])
    rows = [examine(p) for p in sorted(folder.glob("*.npz"))]
    assert len(rows) == 12
    totals = {k: sum(row[k] for row in rows) for k in rows[0] if k != "stream"}
    assert totals["N"] == 196608 and totals["outside"] == 36951
    assert math.isclose(totals["full_nats"]/totals["N"], .0005680295383, abs_tol=1e-12)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "independent_by_stream.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (destination / "independent_totals.json").write_text(json.dumps(totals, indent=2) + "\n")
    print(json.dumps(totals, indent=2))
