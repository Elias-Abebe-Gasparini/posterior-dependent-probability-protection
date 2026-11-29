"""Compare the recomputed tables and prospective head selections with the archive."""
import argparse
import csv
import json
import math
from pathlib import Path


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def compare(field, expected, observed):
    if expected == observed:
        return
    try:
        same = math.isclose(float(expected), float(observed), abs_tol=1e-10, rel_tol=0)
    except ValueError:
        same = False
    if not same:
        raise ValueError(f"{field}: archived {expected!r}, observed {observed!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    here = Path(__file__).resolve().parent
    for name, expected_count in (("conditions", 72), ("paired_intervals", 30), ("setting_draw_differences", 36)):
        archived = rows(here / "expected" / f"{name}.csv")
        observed = rows(output / f"{name}.csv")
        if len(archived) != expected_count or len(observed) != expected_count:
            raise ValueError(f"{name}: expected {expected_count} rows")
        for idx, (old, new) in enumerate(zip(archived, observed), start=1):
            if set(old) != set(new):
                raise ValueError(f"{name} row {idx}: fields differ")
            for key in old:
                compare(f"{name} row {idx} field {key}", old[key], new[key])
        print(f"Verified {expected_count} rows of {name}.")

    evidence = here / "provenance"
    candidates = rows(evidence / "guide_scores.csv")
    heads = rows(evidence / "selected_heads.csv")
    if len(candidates) != 372 or len(heads) != 12:
        raise ValueError("Incomplete validation selection records.")
    for head in heads:
        grid = [r for r in candidates if all(r[k] == head[k] for k in ("model", "corpus", "draw"))]
        if len(grid) != 31:
            raise ValueError("Incomplete validation candidate grid.")
        for arm in ("dynamic", "fixed"):
            key = arm + "_guide_nll"
            best = min(grid, key=lambda x: float(x[key]))
            if best["candidate"] != head[arm + "_candidate"] or best["sha256"] != head["head_sha256"]:
                raise ValueError("Recovered candidate disagrees with the head lock.")
            compare(key, best[key], head[key])
    audit = json.loads((output / "verification.json").read_text(encoding="utf-8"))
    expected_audit = json.loads((here / "expected" / "verification.json").read_text(encoding="utf-8"))
    for key, value in expected_audit.items():
        if key == "half_floor_prediction_max_error":
            if not 0 <= audit[key] < 1e-11:
                raise ValueError(f"Unexpected prediction error: {audit[key]}")
        elif audit[key] != value:
            raise ValueError(f"Audit mismatch for {key}")
    print("Verified both validation objectives for 12 heads and the replay audit.")


if __name__ == "__main__":
    main()
