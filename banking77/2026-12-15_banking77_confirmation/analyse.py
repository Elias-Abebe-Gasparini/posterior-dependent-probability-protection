"""Evaluate the locked routing contrasts. Bootstrap the same query jointly across families."""
from common import *
import numpy as np
import pandas as pd

PAIRS = (("dynamic","ordinary"),("dynamic","fixed"),("fixed","ordinary"),("dynamic","frozen"))

def summarise():
    check_lock()
    df = pd.read_csv(OUT/"paired_predictions.csv")
    fits = read_json(PILOT/"results/fit_summary.json")["families"]
    ids = sorted(df.uid.unique())
    eligible = pd.read_csv(OUT/"eligibility.csv").query("disposition == 'eligible'")
    assert set(ids) == set(eligible.uid) and len(ids) == len(eligible)
    assert len(df)==len(ids)*len(FAMILIES)*len(DESIGNS)*len(LOADS)
    assert not df.duplicated(["uid","family","alignment","workload"]).any()
    policies, contrasts, macro, design_cells = [], [], [], []
    for (design,load), group in df.groupby(["alignment","workload"]):
        frames = {f:group[group.family==f].set_index("uid").loc[ids] for f in FAMILIES}
        for fam, f in frames.items():
            support = set(fits[fam]["support"])
            inside = f.inside.astype(bool)
            assert np.array_equal(inside,f.truth.isin(support))
            assert 0 < inside.sum() < len(ids)
            for arm in ARMS:
                correct = f[arm+"_prediction"]==f.truth
                into = f[arm+"_prediction"].isin(support)
                assert np.array_equal(correct,f[arm+"_correct"])
                assert np.array_equal(into,f[arm+"_into_S"])
                breach = f[arm+"_outside_ratio"] < 0.5-1e-10
                if arm in ("fixed","dynamic"):
                    assert not breach.any()
                policies.append(dict(alignment=design,workload=load,family=fam,arm=arm,
                    outside_n=int((~inside).sum()),inside_n=int(inside.sum()),outside_to_inside=int(into[~inside].sum()),
                    crossroute_per_1000=1000*into[~inside].mean(),inside_correct=int(correct[inside].sum()),
                    inside_accuracy_pct=100*correct[inside].mean(),all_correct=int(correct.sum()),all_accuracy_pct=100*correct.mean(),
                    mean_query_nll=f[arm+"_nll"].mean(),weighted_75_nll=.75*f.loc[inside,arm+"_nll"].mean()+.25*f.loc[~inside,arm+"_nll"].mean(),
                    projections=int(f[arm+"_corrected"].sum()),probe_floor_breaches=int(breach.sum()),
                    outside_target_breaches=int((~inside & breach).sum())))
        for arm,base in PAIRS:
            cells = []
            family_rows = []
            for fam, f in frames.items():
                inside = f.inside.to_numpy(dtype=bool)
                outside = ~inside
                before = f[base+"_into_S"].to_numpy()
                after = f[arm+"_into_S"].to_numpy()
                exact_before = f[base+"_correct"].to_numpy()
                exact_after = f[arm+"_correct"].to_numpy()
                saved = outside & (before>after)
                introduced = outside & (after>before)
                diff = (before-after)*outside
                acdiff = (exact_after-exact_before)*inside
                cell = np.column_stack((outside,diff,inside,acdiff))
                cells.append(cell)
                row = dict(alignment=design,workload=load,family=fam,arm=arm,baseline=base,outside_n=int(outside.sum()),
                           inside_n=int(inside.sum()),base_misroutes=int(before[outside].sum()),arm_misroutes=int(after[outside].sum()),
                           prevented=int(saved.sum()),introduced=int(introduced.sum()),restored_exact=int(exact_after[saved].sum()),
                           displaced_exact=int(exact_before[introduced].sum()),
                           net_per_1000=1000*diff.sum()/outside.sum(),inside_delta_pp=100*acdiff.sum()/inside.sum())
                family_rows.append(row)
                contrasts.append(row)
            cell = np.stack(cells,axis=1)
            rec = dict(alignment=design,workload=load,arm=arm,baseline=base,queries=len(ids),
                       distinct_outside_switches=int((np.abs(cell[:,:,1]).sum(axis=1)>0).sum()),
                       positive_families=sum(r["net_per_1000"]>0 for r in family_rows))
            for field in ("outside_n","inside_n","base_misroutes","arm_misroutes","prevented","introduced","restored_exact","displaced_exact"):
                rec[field] = sum(r[field] for r in family_rows)
            for field in ("net_per_1000","inside_delta_pp"):
                rec[field] = np.mean([r[field] for r in family_rows])
            macro.append(rec)
            design_cells.append(cell)
    # Matrix columns are summed using the same paired bootstrap multiplicities.
    features = np.stack(design_cells,axis=1).reshape(len(ids),-1).astype(float)
    rng = np.random.default_rng(952072)
    route_boot, acc_boot = [], []
    for start in range(0,5000,50):
        draws = rng.integers(len(ids),size=(50,len(ids)))
        counts = np.stack([np.bincount(draw,minlength=len(ids)) for draw in draws]).astype(float)
        totals = (counts @ features).reshape(50,len(macro),len(FAMILIES),4)
        assert np.all(totals[:,:,:,[0,2]]>0)
        route_boot.append((1000*totals[:,:,:,1]/totals[:,:,:,0]).mean(axis=2))
        acc_boot.append((100*totals[:,:,:,3]/totals[:,:,:,2]).mean(axis=2))
    for key, series in (("net",route_boot),("inside",acc_boot)):
        ci = np.percentile(np.concatenate(series),[2.5,97.5],axis=0)
        for i,rec in enumerate(macro):
            rec[key+"_low"],rec[key+"_high"] = ci[:,i]
    write_csv(OUT/"policy_results.csv",policies)
    write_csv(OUT/"family_contrasts.csv",contrasts)
    write_csv(OUT/"paired_summary.csv",macro)
    primary = {r["alignment"]:r for r in macro if r["workload"]=="primary_75" and r["arm"]=="dynamic" and r["baseline"]=="ordinary"}
    a = primary["separately_tuned"]
    b = primary["matched_strength"]
    criteria = dict(net_at_least_5=bool(a["net_per_1000"]>=5), positive_interval=bool(a["net_low"]>0),
                    two_positive_families=bool(a["positive_families"]>=2), ten_distinct_switches=bool(a["distinct_outside_switches"]>=10),
                    inside_lower_bound_above_minus_one=bool(a["inside_low"]>-1))
    passed = all(criteria.values())
    write_json(OUT/"decision.json",dict(policy_practical_confirmation=passed, policy_criteria=criteria,
               matched_nominal_interval_positive=bool(b["net_low"]>0), matched_sequential_confirmation=bool(passed and b["net_low"]>0),
               matched_point_at_least_five=bool(b["net_per_1000"]>=5), paired_bootstrap_replicates=5000, seed=952072))
    print(pd.DataFrame(primary).to_string())

if __name__ == "__main__":
    summarise()

