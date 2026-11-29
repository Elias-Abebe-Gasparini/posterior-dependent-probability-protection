"""Post-confirmation mechanism analysis of release v1.0.0 at its primary floor."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

RHO = 0.5
EPS = 1e-12
REGIMES = ("all", "neither", "fixed_only", "both")
STATS = ("specialist_cost", "local_cost", "issued_cost", "history_remainder",
         "actual_fixed_minus_dynamic", "symmetric_direct", "symmetric_history",
         "extra_specialist_outside_mass", "extra_issued_outside_mass", "excess_specialist_kl",
         "local_weight", "outer_weight")


def load_replay(repository):
    path = repository / "aligned/replay.py"
    spec = importlib.util.spec_from_file_location("published_causal_replay", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.replay


def projection_threshold(w):
    c = np.zeros_like(w)
    # This branch also implements c(0)=0 without evaluating a division by zero.
    active = w > 1.0 - RHO
    c[active] = 1.0 - (1.0 - RHO) / w[active]
    return c


def mix_log_ratio(weight, log_ratio):
    # The log-domain mixture is defined at both w=0 and w=1.
    with np.errstate(divide="ignore"):
        return np.logaddexp(np.log1p(-weight), np.log(weight) + log_ratio)


def bernoulli_kl(adjusted, raw):
    return adjusted * np.log(adjusted / raw) + (1 - adjusted) * (
        np.log1p(-adjusted) - np.log1p(-raw))


def score_policy(inp, w, v, threshold):
    r, u = inp["r"], inp["u"]
    adjusted_ratio = np.maximum(r, threshold)
    raw_mass, adjusted_mass = u * r, u * adjusted_ratio
    # Unchanged predictions can have a stored mass rounded to one. Applying
    # the identity directly avoids evaluating a spurious log(0)-log(0).
    changed = r < threshold
    outside = changed & inp["outside"]
    inside = changed & ~inp["outside"]
    correction = np.zeros_like(r)
    correction[outside] = np.log(adjusted_ratio[outside]) - np.log(r[outside])
    correction[inside] = np.log1p(-adjusted_mass[inside]) - np.log1p(-raw_mass[inside])
    kl = np.zeros_like(r)
    kl[changed] = bernoulli_kl(adjusted_mass[changed], raw_mass[changed])
    specialist = inp["q"] - inp["p"] + correction
    local = mix_log_ratio(w, specialist)
    issued = mix_log_ratio(v, local)
    return {"specialist": specialist, "local": local, "issued": issued,
            "mass": adjusted_mass, "kl": kl}


def grouped_rows(corpus, model, draw):
    return (("all", "all"), ("corpus", corpus), ("model", model),
            ("model_corpus", f"{model}_{corpus}"), ("cell", f"{model}_{corpus}_draw_{draw}"))


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def audit_close(x, y, atol, name):
    err = float(np.max(np.abs(x - y)))
    if not np.isfinite(err) or err > atol:
        raise ValueError(f"{name}: maximum absolute discrepancy {err:g} exceeds {atol:g}")
    return err


def record_counts(store, ids, mask, measures, flags):
    count = int(mask.sum())
    sums = {name: float(values[mask].sum(dtype=np.float64)) for name, values in measures.items()}
    counts = {name: int(np.count_nonzero(values & mask)) for name, values in flags.items()}
    for identifier in ids:
        row = store[identifier]
        row["positions"] += count
        for name, value in sums.items():
            row[name] += value
        for name, value in counts.items():
            row[name] += value


def emit(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_inputs(repository):
    manifest = Path(__file__).resolve().with_name("aligned_sources_v1.0.0.sha256")
    expected_manifest = "d7e72492d30388f487f47d41cb12bfa58a11c6c5131739004f429da4a16e82f5"
    with manifest.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected_manifest:
            raise ValueError("Input manifest differs from published v1.0.0.")
    checked = 0
    for entry in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = entry.split("  ", 1)
        if not name.startswith("aligned/"):
            continue
        with (repository / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("Input checksum differs: " + name)
        checked += 1
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for completed tables")
    args = parser.parse_args()
    repository = args.repository.resolve(strict=True)
    if args.output.exists():
        raise ValueError("Choose a new output directory.")
    checksums = check_inputs(repository)
    replay = load_replay(repository)
    store = defaultdict(lambda: defaultdict(float))
    max_err = {"replay_vs_archived": 0., "independent_one_step_vs_live": 0., "decomposition": 0.}
    for corpus in ("science", "python"):
        for model in ("gpt2", "pythia"):
            for draw in range(3):
                path = repository / "aligned/input/records/predictions" / f"{model}_{corpus}_draw_{draw}.npz"
                with np.load(path, allow_pickle=False) as raw:
                    inp = {k: raw[k] for k in ("q", "p", "r", "u", "outside")}
                    outcomes = {h: raw[h + "_nll"] for h in ("dynamic", "fixed")}
                r, u, outside = inp["r"], inp["u"], inp["outside"]
                if r.shape != (512, 32) or not np.all((r > 0) & (u > 0) & (u <= 1) & (r*u <= 1)):
                    raise ValueError("Invalid shape or softmax masses in " + path.name)
                live = {h: replay(**inp, arm=h, rho=RHO) for h in ("dynamic", "fixed")}
                C = outcomes["fixed"] - outcomes["dynamic"]
                history_measures = {}
                for h, result in live.items():
                    w, v = result["w"], result["v"]
                    threshold = projection_threshold(w)
                    D = score_policy(inp, w, v, threshold)
                    F = score_policy(inp, w, v, RHO)
                    uncorrected_local_ratio = 1 - w + w * r
                    if np.any((r >= threshold) & (uncorrected_local_ratio < RHO - EPS)):
                        raise ValueError("A classified feasible raw local mixture breaches the floor.")
                    if np.any((r < threshold) & (uncorrected_local_ratio > RHO + EPS)):
                        raise ValueError("An infeasible classification already meets the floor.")
                    if np.any((r < (threshold if h=="dynamic" else RHO)) != result["correction"]):
                        raise ValueError("Binding indicator differs from released replay.")
                    excess = F["mass"] - D["mass"]
                    direct = D["issued"] - F["issued"]
                    live_step = D if h == "dynamic" else F
                    err = audit_close(result["nll"], outcomes[h], 1e-11, "causal replay")
                    max_err["replay_vs_archived"] = max(max_err["replay_vs_archived"], err)
                    err = audit_close(inp["q"] - live_step["issued"], result["nll"], 1e-11, "independent scoring")
                    max_err["independent_one_step_vs_live"] = max(max_err["independent_one_step_vs_live"], err)
                    if np.min(F["kl"]-D["kl"]) < -1e-12 or np.min(excess) < -EPS:
                        raise ValueError("A fixed floor reduced specialist distortion.")
                    if np.any(direct[outside] > EPS) or np.any(direct[~outside] < -EPS):
                        raise ValueError("Wrong one-step cost sign conditional on target group.")
                    masks = {"all": np.ones(r.shape, dtype=bool), "neither": r >= RHO,
                             "fixed_only": (r < RHO) & (r >= threshold), "both": r < threshold}
                    if not np.all(sum(masks[k].astype(int) for k in REGIMES[1:]) == 1):
                        raise ValueError("Strata do not partition the input.")
                    flags = {"outside_targets": outside, "stored_mass_at_one": ((u == 1) | (r*u == 1)),
                             "ratio_gap_over_tol": (np.maximum(r,RHO) - np.maximum(r,threshold)) > EPS,
                             "w_exactly_zero": w == 0, "w_exactly_one": w == 1,
                             "v_exactly_zero": v == 0, "v_exactly_one": v == 1,
                             "fixed_threshold_ties_within_tol": np.abs(r - RHO) <= EPS,
                             "dynamic_threshold_ties_within_tol": np.abs(r - threshold) <= EPS}
                    values = {"specialist_cost": D["specialist"]-F["specialist"], "local_cost": D["local"]-F["local"],
                              "issued_cost": direct, "history_remainder": C-direct, "actual_fixed_minus_dynamic": C,
                              "extra_specialist_outside_mass": excess, "extra_issued_outside_mass": v*w*excess,
                              "excess_specialist_kl": F["kl"]-D["kl"], "local_weight": w, "outer_weight": v}
                    history_measures[h] = (masks, values, flags, D["issued"], F["issued"])
                Md, Mf = history_measures["dynamic"], history_measures["fixed"]
                symmetric_direct = (Md[1]["issued_cost"] + Mf[1]["issued_cost"]) / 2
                # Minus log loss is the log probability ratio; the shared log(q) cancels.
                symmetric_history = ((Md[3] - Mf[3]) + (Md[4] - Mf[4])) / 2
                err = audit_close(C, symmetric_direct + symmetric_history, 1.1e-11, "two-path decomposition")
                max_err["decomposition"] = max(max_err["decomposition"], err)
                for h, (regimes, values, flags, _, _) in history_measures.items():
                    values.update(symmetric_direct=symmetric_direct, symmetric_history=symmetric_history)
                    for regime, mask in regimes.items():
                        for group, outcome_mask in (("all", True), ("inside", ~outside), ("outside", outside)):
                            ids = [(scope, name, h, regime, group) for scope, name in grouped_rows(corpus, model, draw)]
                            record_counts(store, ids, mask & outcome_mask, values, flags)

    rows = []
    for (scope, name, history, regime, group), s in store.items():
        total = int(store[(scope, name, history, "all", "all")]["positions"])
        n = int(s["positions"])
        row = dict(scope=scope, name=name, history=history, regime=regime, target_group=group,
                   scope_positions=total, positions=n, fraction_of_scope=n/total)
        for key in STATS:
            row[key + "_mean"] = safe_ratio(s[key], n)
            if key in ("issued_cost", "history_remainder", "actual_fixed_minus_dynamic", "symmetric_direct", "symmetric_history"):
                row[key + "_contribution_per_scope_position"] = s[key] / total
        for key in flags:
            row[key] = int(s[key])
        rows.append(row)
    headline = store[("all", "all", "dynamic", "all", "all")]
    paired_path = repository / "aligned/expected/locked_panel/paired_intervals.csv"
    with paired_path.open(encoding="utf-8", newline="") as f:
        expected = next(row for row in csv.DictReader(f) if row["scope"] == "all" and row["interval"] == "conditional")
    actual = headline["actual_fixed_minus_dynamic"] / headline["positions"]
    if (not math.isclose(actual, -float(expected["difference"]), rel_tol=0, abs_tol=1e-11)
            or headline["positions"] != 196608 or headline["outside_targets"] != 36951):
        raise ValueError("Published cost or denominators did not reproduce.")
    args.output.mkdir(parents=True)
    emit(args.output/"mechanism.csv", rows)
    audit = dict(repository_version="v1.0.0", commit="f449a990f5fc3c024b324cc5f8fcb68b4fe06d20",
                 aligned_input_checksums=checksums, rho=RHO, positions=int(headline["positions"]),
                 outside_targets=int(headline["outside_targets"]), dropped_positions=0,
                 fixed_minus_dynamic_nats_per_position=actual, released_dynamic_minus_fixed=expected,
                 maximum_absolute_errors=max_err, numpy=np.__version__,
                 history_conditioning="Pre-target archived order; within-regime columns are descriptive.")
    (args.output/"verification.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
