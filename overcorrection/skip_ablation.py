"""Replay a fixed floor that is skipped when its local mixture already meets the floor."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from independent_check import logmix, specialist


def run_arm(raw, ratio, mass, outside, arm):
    documents, width = ratio.shape
    odds = np.zeros(documents)
    log_local = np.empty_like(ratio)
    local_outside_ratio = np.empty_like(ratio)
    actions = 0
    for j in range(width):
        rj = ratio[:, j]
        minimum = -0.5 * np.expm1(-np.maximum(odds, 0))
        if arm == "fixed":
            floor = .5
        elif arm == "dynamic":
            floor = minimum
        else:
            floor = np.where(rj < minimum, .5, 0.)
        actions += int((rj < floor).sum())
        log_specialist = specialist(raw[:, j], rj, mass[:, j], outside[:, j], floor)
        log_local[:, j] = logmix(odds, log_specialist)
        local_outside_ratio[:, j] = np.exp(logmix(odds, np.log(np.maximum(rj, floor))))
        odds += log_specialist
    outer = np.zeros(ratio.size)
    outer[1:] = np.cumsum(log_local.ravel()[:-1])
    outer = outer.reshape(ratio.shape)
    log_issued = logmix(outer, log_local)
    issued_ratio = np.exp(logmix(outer, np.log(local_outside_ratio)))
    return log_local.sum(axis=1), log_issued, issued_ratio, actions


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(folder, output):
    if output.exists():
        raise ValueError("Choose a new output directory")
    output.mkdir(parents=True)
    records = folder / "input" / "records"
    docs = [json.loads(row) for row in (records / "documents.jsonl").read_text().splitlines()]
    contrasts = (("fixed", "skip"), ("skip", "dynamic"), ("fixed", "dynamic"))
    bank, conditions, point_intervals = {}, [], []
    with np.load(records / "bootstrap_counts.npz", allow_pickle=False) as bootstrap:
        for corpus in ("python", "science"):
            cluster = np.array([d["cluster"] for d in docs if d["corpus"] == corpus])
            counts = np.vstack((np.ones(len(np.unique(cluster))), bootstrap[corpus+"_cluster_counts"])).astype(np.float64)
            denom = 32 * counts.sum(axis=1)
            assert len(cluster) == 512 and counts.shape == (20001, 512) and np.all(denom == 32 * 512)
            for model in ("gpt2", "pythia"):
                for draw in range(3):
                    subs = {}
                    with np.load(records / "predictions" / f"{model}_{corpus}_draw_{draw}.npz", allow_pickle=False) as rec:
                        raw = rec["q"] - rec["p"]
                        for arm in ("fixed", "skip", "dynamic"):
                            passage, issued, u_ratio, actions = run_arm(raw, rec["r"], rec["u"], rec["outside"], arm)
                            # log(H/Q) = log((1 + M/Q) / 2) over each resampled stream.
                            log_mq = counts @ np.bincount(cluster, weights=passage, minlength=512)
                            issued_excess = math.log(2.) - np.logaddexp(0, log_mq)
                            assert abs(issued_excess[0] + issued.sum()) < 1e-8
                            if arm != "skip":
                                assert np.max(np.abs(rec["q"] - issued - rec[arm+"_nll"])) < 1e-10
                            breaches = int((u_ratio < .5-1e-10).sum())
                            passage_violations = int((-issued.sum(axis=1) > math.log(2.) + 1e-8).sum())
                            assert breaches == passage_violations == 0
                            conditions.append(dict(corpus=corpus, model=model, draw=draw, arm=arm,
                                evaluations=issued.size, passages=len(passage), specialist_projections=actions,
                                mean_nll=float((rec["q"]-issued).mean()), floor_breaches=breaches,
                                passage_bound_breaches=passage_violations))
                            subs[arm] = issued_excess / denom
                    bank[model, corpus, draw] = {first+"_minus_"+second: subs[first] - subs[second] for first, second in contrasts}
    for scope in ("all", "python", "science", "gpt2", "pythia"):
        selected = [data for key, data in bank.items() if scope == "all" or scope in key[:2]]
        sums = []
        for first, second in contrasts:
            name = first+"_minus_"+second
            series = np.mean([reg[name] for reg in selected], axis=0)
            lo, hi = np.quantile(series[1:], [.025, .975])
            point_intervals.append(dict(scope=scope, contrast=name, streams=len(selected),
                                        positions_per_arm=16384*len(selected), estimate=series[0], lower95=lo, upper95=hi))
            sums.append(series)
        assert np.max(np.abs(sums[0]+sums[1]-sums[2])) < 1e-14
    primary = next(row for row in point_intervals if row["scope"]=="all" and row["contrast"]=="fixed_minus_dynamic")
    assert abs(primary["estimate"]-.0005680295383)<1e-12
    assert abs(primary["lower95"]-.0003856349649)<1e-12 and abs(primary["upper95"]-.0007254960944)<1e-12
    table(output / "ablation_conditions.csv", conditions)
    table(output / "ablation_intervals.csv", point_intervals)
    print(json.dumps([r for r in point_intervals if r["scope"]=="all"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.aligned, args.output)
