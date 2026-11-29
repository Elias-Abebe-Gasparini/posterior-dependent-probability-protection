"""Recalculate selected manuscript results using only the Python standard library."""
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def check(value, expected, label, tolerance=1e-10):
    if not math.isclose(value, expected, rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"{label}: {value} differs from expected {expected}")
    return value


def identifier():
    rows = read("identifier_scores.csv")
    outside = [r for r in rows if r["outside"].lower() == "true"]
    result = {
        "site_setting_pairs": check(len(rows), 13052, "site–setting pairs"),
        "distinct_sites": check(len({r["site_index"] for r in rows}), 3263, "sites"),
        "repositories": check(len({r["repository_index"] for r in rows}), 42, "repositories"),
        "outside_pairs": check(len(outside), 3151, "outside pairs"),
    }
    for arm in ("frozen", "ordinary", "fixed", "protected"):
        result[arm + "_correct"] = check(sum(int(r[arm]) for r in rows), 2928 if arm == "frozen" else 2948, arm)
    result["different_correctness_ordinary_vs_protected"] = check(sum(r["ordinary"] != r["protected"] for r in rows), 0, "discordant correctness")
    # From negative log probability, p_arm / p_frozen = exp(NLL_frozen - NLL_arm).
    for arm in ("ordinary", "fixed", "protected"):
        breaches = sum(math.exp(float(r["frozen_first_nll"]) - float(r[arm + "_first_nll"])) < 0.5 - 1e-10 for r in outside)
        result[arm + "_first_token_breaches"] = check(breaches, 82 if arm == "ordinary" else 0, arm + " outside floor")
    return result


def macro_error(rows, group, predicted, actual):
    per_run = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in group)
        per_run[key].append(abs(math.log2(float(row[predicted]) / float(row[actual]))))
    return statistics.mean(statistics.mean(errors) for errors in per_run.values()), len(per_run)


def geometry():
    pilot = read("saturation_pilot.csv")
    raw = read("saturation_intervention.csv")
    for rows, target in ((pilot, "restricted_step"), (raw, "step")):
        if any((int(r[target]) <= 160) != bool(int(r["observed"])) for r in rows):
            raise ValueError("Inconsistent event and censoring flags")
    out = {"pilot_rows": check(len(pilot), 1720, "pilot rows"),
           "pilot_censored": check(sum(int(r["observed"]) == 0 for r in pilot), 198, "pilot censored")}
    for col, target in (("coupled_logit", 0.054), ("frozen_output", 0.836)):
        error, runs = macro_error(pilot, ["task", "seed", "width", "rate"], col, "restricted_step")
        out[col] = check(error, target, col, 0.0005)
        out["pilot_nonempty_runs"] = check(runs, 124, "pilot runs")
    expected = read("saturation_first_step_sensitivity.csv")
    checks = 0
    for entry in expected:
        if entry["method"] not in ("logit", "output", "stable_output"):
            continue
        sample = [r for r in raw if r["mult"] == entry["mult"]]
        if entry["subset"] != "all":
            sample = [r for r in sample if int(r["step"]) > 1]
        if entry["subset"] == "observed_after_first":
            sample = [r for r in sample if int(r["observed"])]
        error, runs = macro_error(sample, ["task", "seed", "width", "mult", "schedule"], entry["method"], "step")
        check(error, float(entry["run_macro_log_error"]), "intervention run-macro error")
        check(len(sample), int(entry["n"]), "intervention rows")
        check(runs, int(entry["nonempty_runs"]), "intervention runs")
        checks += 1
    out["intervention_method_subset_checks"] = checks
    return out


def historical():
    rows = [r for r in read("historical_conditions.csv") if r["cohort"] == "primary"]
    ordinary = [r for r in rows if r["arm"] == "nested_raw"]
    estimates = read("historical_paired_intervals.csv")
    match = next(r for r in estimates if (r["cohort"], r["test"], r["comparator"]) == ("primary", "all", "nested_fixed_floor"))
    return {
        "ordinary_contexts": check(sum(int(r["positions"]) for r in ordinary), 40960, "ordinary contexts"),
        "ordinary_context_breaches": check(sum(int(r["violations"]) for r in ordinary), 2902, "ordinary context breaches"),
        "ordinary_realised_outside_breaches": check(sum(int(r["realized_violations"]) for r in ordinary), 108, "ordinary realised breaches"),
        "published_dynamic_minus_fixed": check(float(match["difference"]), -0.000238, "archived contrast", 0.0000005),
    }


if __name__ == "__main__":
    print(json.dumps({"identifier": identifier(), "saturation": geometry(), "earlier_replay": historical()}, indent=2))
