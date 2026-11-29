"""Independent scalar check of the skip-only ablation against its output table."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def invlogit(odds):
    if odds >= 0:
        return 1 / (1 + math.exp(-odds))
    ex = math.exp(odds)
    return ex / (1 + ex)


def replay_one(archive):
    with np.load(archive, allow_pickle=False) as saved:
        q, p, r, u, outside = (saved[k].tolist() for k in ("q", "p", "r", "u", "outside"))
    outer_odds, projections, floor_breaches = 0., 0, 0
    issued, passage_excesses, local_advantages = [], [], []
    for j, frozen in enumerate(q):
        inner_odds = 0.
        local_losses, scores = [], []
        for t, q_nll in enumerate(frozen):
            w, v = invlogit(inner_odds), invlogit(outer_odds)
            ratio, mass = r[j][t], u[j][t]
            # The action is decided from the raw local distribution before the target.
            bind = (1 - w) + w * ratio < 0.5
            issued_ratio = (1-v) + v * ((1-w) + w*(0.5 if bind else ratio))
            projections += int(bind)
            floor_breaches += int(issued_ratio < 0.5 - 1e-10)
            log_specialist_ratio = q_nll - p[j][t]
            if bind:
                if outside[j][t]:
                    log_specialist_ratio += math.log(0.5 / ratio)
                else:
                    log_specialist_ratio += math.log1p(-0.5 * mass) - math.log1p(-ratio * mass)
            local_ratio = (1-w) + w * math.exp(log_specialist_ratio)
            issued_log_ratio = math.log((1-v) + v * local_ratio)
            scores.append(q_nll - issued_log_ratio)
            local_losses.append(q_nll - math.log(local_ratio))
            inner_odds += log_specialist_ratio
            outer_odds += math.log(local_ratio)
        passage_excesses.append(math.fsum(a-b for a,b in zip(scores, frozen)))
        local_advantages.append(math.fsum(a-b for a,b in zip(frozen, local_losses)))
        issued.extend(scores)
    frozen_excess = math.fsum(passage_excesses)
    local_advantage = math.fsum(local_advantages)
    # Half-prior stream identity, checked in a stable form without exponentiating large odds.
    expected = math.log(2) - (max(0., local_advantage) + math.log1p(math.exp(-abs(local_advantage))))
    return {"specialist_projections": projections, "mean_nll": math.fsum(issued)/len(issued),
            "floor_breaches": floor_breaches,
            "passage_bound_breaches": sum(x > math.log(2)+1e-8 for x in passage_excesses),
            "stream_identity_error": abs(expected-frozen_excess)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--ablation-conditions", type=Path, required=True)
    parser.add_argument("--write-verification", type=Path)
    args = parser.parse_args()
    with args.ablation_conditions.open(newline="", encoding="utf-8-sig") as stream:
        rows = [r for r in csv.DictReader(stream) if r["arm"] == "skip"]
    if len(rows) != 12 or len({(r["corpus"], r["model"], r["draw"]) for r in rows}) != len(rows):
        raise ValueError("Expected the twelve skip-only streams.")
    totals = {"specialist_projections": 0, "floor_breaches": 0, "passage_bound_breaches": 0}
    means, errors, identities = [], [], []
    for row in rows:
        filename = f"{row['model']}_{row['corpus']}_draw_{row['draw']}.npz"
        result = replay_one(args.repository / "aligned/input/records/predictions" / filename)
        if int(row["evaluations"]) != 16384 or int(row["passages"]) != 512:
            raise ValueError(filename)
        for field in totals:
            if result[field] != int(row[field]):
                raise ValueError((filename, field, result[field], row[field]))
            totals[field] += result[field]
        means.append(result["mean_nll"])
        errors.append(abs(result["mean_nll"]-float(row["mean_nll"])))
        identities.append(result["stream_identity_error"])
    if max(errors) > 1e-12 or max(identities) > 1e-8:
        raise ValueError((max(errors), max(identities)))
    output = dict(cells=12, positions=196608, **totals, mean_nll=math.fsum(means)/12,
                  max_abs_cell_mean_nll_error=max(errors), max_abs_stream_identity_error=max(identities))
    print(json.dumps(output, indent=2))
    if args.write_verification:
        with args.write_verification.open("x", encoding="utf-8") as f:
            f.write(json.dumps(output, indent=2)+"\n")


if __name__ == "__main__":
    main()
