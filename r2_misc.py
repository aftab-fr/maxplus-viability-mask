"""
Additional analyses for the second revision.

  * R2-m2  interval estimates (95%) of event rates: share of seed-days with a
           late job or a deadline-relevant shield override. Two-level
           bootstrap as for the costs: seeds resampled with replacement and
           days resampled in circular 7-day blocks within each test year.
  * R2-m4  stale plan with and without the mask on the same days.
  * R2-m5  share of the savings that comes from negative-price hours: costs
           recomputed with the import price floored at zero.
  * R3-4   exact Wilcoxon p-values of Table 5 (written by make_rev_tables.py).

Output: results/r2_misc.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from baselines import ScheduleSpace
from data_loader import HourlyDataset
from factory_env import grid_cost

RES = Path("results")
N_BOOT = 4000
BLOCK = 7
M = "MaskablePPO + max-plus mask (proposed)"
P = "PPO + deadline penalty"
S = "PPO + post-hoc shield"
E = "Max-plus EMPC (forecast)"
L = "Latest start (11-13 h)"
B = "Best block (forecast)"
O = "Oracle (perfect information)"


def _blocks(n, rng):
    starts = rng.integers(0, n, int(np.ceil(n / BLOCK)))
    return (starts[:, None] + np.arange(BLOCK)[None, :]).ravel()[:n] % n


def rate_ci(df, event, seed_col="seed", seed=0):
    """df: one row per (year, date, seed) with a 0/1 column `event`.
    Returns rate (%) and its 95% two-level bootstrap interval."""
    rng = np.random.default_rng(seed)
    mats = []
    for _, g in df.groupby("year"):
        mats.append(g.pivot_table(index="date", columns=seed_col, values=event,
                                  aggfunc="max").sort_index().to_numpy(float))
    rate = 100 * float(np.mean(np.concatenate([m.ravel() for m in mats])))
    if rate == 0:
        return dict(rate=0.0, lo=0.0, hi=0.0, n=int(len(df)))
    boots = np.empty(N_BOOT)
    for k in range(N_BOOT):
        tot, cnt = 0.0, 0
        for m in mats:
            idx = _blocks(m.shape[0], rng)
            cols = rng.integers(0, m.shape[1], m.shape[1])
            sub = m[idx][:, cols]
            tot += sub.sum()
            cnt += sub.size
        boots[k] = 100 * tot / cnt
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(rate=rate, lo=float(lo), hi=float(hi), n=int(len(df)))


def event_rates():
    out = {}
    dc = pd.read_csv(RES / "daily_costs.csv")
    g = dc[(dc.sigma == 0.15) & dc.year.isin([2020, 2023])].copy()
    g["late"] = (g.violations > 0).astype(int)
    g["ovr"] = (g.safety_interventions > 0).astype(int)
    out["D23_penalty_late"] = rate_ci(g[g.method == P], "late")
    out["D23_shield_ovr"] = rate_ci(g[g.method == S], "ovr")
    sh = pd.read_csv(RES / "deadline_shift.csv")
    sh["late"] = (sh.violations > 0).astype(int)
    sh["ovr"] = (sh.safety_interventions > 0).astype(int)
    for D, k in ((21.0, "D21"), (19.0, "D19")):
        h = sh[sh.deadline == D]
        out[f"{k}_penalty_late"] = rate_ci(h[h.method == P], "late")
        out[f"{k}_shield_ovr"] = rate_ci(h[h.method == S], "ovr")
    ab = pd.concat([pd.read_csv(RES / "rev_ablation.csv"), pd.read_csv(RES / "rev_cfga.csv")])
    ab["group"] = ab.run.str.replace(r"_s\d+$", "", regex=True)
    ab["seed"] = ab.run.str.extract(r"_s(\d+)$").astype(float)
    ab["late"] = (ab.viol > 0).astype(int)
    ab["ovr"] = (ab.safety > 0).astype(int)
    for grp in ("penalty_p150", "penalty_p2000", "penalty_noslack", "penalty_cfgA"):
        h = ab[(ab.D == 19.0) & (ab.group == grp)]
        out[f"D19_{grp}_late"] = rate_ci(h, "late")
    for grp in ("shield_noslack", "shield_cfgA"):
        h = ab[(ab.D == 19.0) & (ab.group == grp)]
        out[f"D19_{grp}_ovr"] = rate_ci(h, "ovr")
    pa = pd.read_csv(RES / "policy_agnostic.csv")
    pa["late_d"] = (pa.late > 0).astype(int)
    for pol in ("stale plan", "threshold", "RL agent", "random"):
        h = pa[(pa.D == 19.0) & (pa.policy == pol) & (~pa.masked)]
        out[f"D19_unmasked_{pol.replace(' ', '_')}_late"] = rate_ci(h, "late_d")
    return out


def stale_plan():
    pa = pd.read_csv(RES / "policy_agnostic.csv")
    h = pa[(pa.D == 19.0) & (pa.policy == "stale plan")]
    un = h[~h.masked].set_index(["year", "date"])
    mk = h[h.masked].set_index(["year", "date"])
    on_time = un.late == 0

    def gap(x):
        return 100 * float(x.cost.sum() / x.oracle.sum() - 1)
    return dict(ontime_days=int(on_time.sum()), all_days=int(len(un)),
                unmasked_gap_ontime=gap(un[on_time]),
                masked_gap_ontime=gap(mk.loc[un[on_time].index]),
                masked_gap_latedays=gap(mk.loc[un[~on_time].index]),
                masked_gap_all=gap(mk))


def negative_prices():
    """Share of the masked agent's saving relative to the latest-start rule
    (and of the EMPC's) that comes from importing at negative prices."""
    space = ScheduleSpace()
    dc = pd.read_csv(RES / "daily_costs.csv")
    out = {}
    for year in (2020, 2023):
        ds = HourlyDataset(f"data/merged_hourly_{year}.csv", verbose=False)
        g = dc[(dc.year == year) & (dc.sigma == 0.15)]
        acc = {}
        neg_h = 0
        for d in ds.dates:
            solar, price = (np.asarray(a, float) for a in ds.get_day(d))
            neg_h += int((price < 0).sum())
            pplus = np.maximum(price, 0.0)
            day = g[g.date == str(d)]
            for m in (M, E, L, O):
                for _, r in day[day.method == m].iterrows():
                    sched = tuple(int(s) for s in str(r.schedule).split())
                    c = space.cost(sched, solar, price)
                    cp = space.cost(sched, solar, pplus)
                    a = acc.setdefault(m, [0.0, 0.0, 0])
                    a[0] += c
                    a[1] += cp
                    a[2] += 1
        mean = {m: (v[0] / v[2], v[1] / v[2]) for m, v in acc.items()}
        res = dict(negative_hours=neg_h)
        for m, k in ((M, "mask"), (E, "empc")):
            sav = mean[L][0] - mean[m][0]
            sav_plus = mean[L][1] - mean[m][1]
            res[f"{k}_saving_vs_latest_pct"] = 100 * sav / mean[L][0]
            res[f"{k}_saving_vs_latest_pct_noneg"] = 100 * sav_plus / mean[L][1]
            res[f"{k}_share_of_saving_from_negative_prices_pct"] = 100 * (sav - sav_plus) / sav
            res[f"{k}_gap_noneg_pct"] = 100 * (mean[m][1] / mean[O][1] - 1)
        out[str(year)] = res
    return out


def main():
    out = dict(event_rates=event_rates(), stale_plan=stale_plan(),
               negative_prices=negative_prices())
    (RES / "r2_misc.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
