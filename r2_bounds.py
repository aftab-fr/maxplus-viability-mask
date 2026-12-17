"""
Bound selection and margin keeping (second revision, R2-M2).

(A) Bound selection from data. The true processing delays are heavy-tailed
    and unbounded: d_ik = dmax_i * X, X ~ lognormal(ln 0.45, 0.6), so that
    the nominal bound dmax is exceeded by about 9% of the operations. The
    bound used by the robust mask and the robust EMPC is the q-quantile of a
    simulated two-year history of observed delays (724 days x 3 jobs per
    machine, independent of the test draws), q in {0.9, 0.95, 0.99, 0.999}.

(B) Margin keeping beyond the assumed bound. In the scenarios of Table S5
    in which the plant violates the bound dmax (random delays up to 2 x dmax,
    systematic delays of 1.25 x dmax), the mask (and the EMPC) are evaluated
    with an inflated bound lambda * dmax, lambda in {1, 1.25, 1.5, 2}.

Test years 2020 and 2023, sigma = 0.15, deadlines 23 h and 19 h, 10 agent
seeds (agents trained without delays, not retrained).
Output: results/r2_bounds.csv, results/r2_bounds.json
"""

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from baselines import empc_measured
from data_loader import HourlyDataset
from evaluate import day_forecast, load_model
from factory_env import PROC_H, FactoryMicrogridEnv

RES = Path("results")
DMAX = np.array([0.25, 0.5, 1.0])
YEARS = (2020, 2023)
SIGMA = 0.15
SEEDS = tuple(range(10))
LN_MU, LN_SD = np.log(0.45), 0.6


def heavy_delays(year, i):
    x = np.random.default_rng([year, i, 7777]).lognormal(LN_MU, LN_SD, (3, 3))
    return x * DMAX


def history_bound(q):
    x = np.random.default_rng(20182019).lognormal(LN_MU, LN_SD, (724 * 3, 3))
    return np.quantile(x, q, axis=0) * DMAX


def bounded_delays(year, i, kappa, mode):
    u = np.random.default_rng([year, i, 4242]).uniform(0, 1, (3, 3))
    if mode == "systematic":
        u = np.ones((3, 3))
    return u * DMAX * kappa


def roll(model, solar, price, fc, dl, D, bound):
    env = FactoryMicrogridEnv(stochastic=False, feasibility="mask", deadline=D,
                              proc_delay_max=bound, mask_model="robust", seed=0)
    env.set_day(solar, price, fc, dl)
    obs, _ = env.reset()
    done = False
    while not done:
        a, _ = model.predict(obs, action_masks=env.action_mask(), deterministic=True)
        obs, _, done, _, info = env.step(int(a))
    return env.total_cost, info["ep_late"], info["ep_lateness_h"], info["ep_mask_empty"]


def run_case(c):
    models = {s: load_model("mask", s) for s in SEEDS}
    bound = np.asarray(c["bound"])
    rows = []
    for year in YEARS:
        ds = HourlyDataset(f"data/merged_hourly_{year}.csv", verbose=False)
        for i, d in enumerate(ds.dates):
            solar, price = (np.asarray(a, float) for a in ds.get_day(d))
            fc = day_forecast(solar, SIGMA, year, i)
            dl = (heavy_delays(year, i) if c["study"] == "quantile"
                  else bounded_delays(year, i, c["kappa"], c["mode"]))
            base = {k: v for k, v in c.items() if k != "bound"}
            base.update(year=year, date=str(d))
            cost, _, late, nop = empc_measured(fc, price, solar, dl,
                                               np.array(PROC_H) + bound, c["D"])
            rows.append(dict(base, method="EMPC", seed=-1, cost=cost, late=late,
                             lateness_h=np.nan, empty=nop))
            for s, m in models.items():
                cost, late, lh, emp = roll(m, solar, price, fc, dl, c["D"], bound)
                rows.append(dict(base, method="Mask", seed=s, cost=cost, late=late,
                                 lateness_h=lh, empty=emp))
    print({k: v for k, v in c.items() if k != "bound"}, flush=True)
    return rows


def main():
    cases = []
    for D in (23.0, 19.0):
        for q in (0.9, 0.95, 0.99, 0.999):
            cases.append(dict(study="quantile", D=D, q=q, mode="heavy", kappa=np.nan,
                              lam=np.nan, bound=list(history_bound(q))))
        for mode, kappa in (("random", 2.0), ("systematic", 1.25)):
            for lam in (1.0, 1.25, 1.5, 2.0):
                cases.append(dict(study="margin", D=D, q=np.nan, mode=mode, kappa=kappa,
                                  lam=lam, bound=list(lam * DMAX)))
    with Pool(4) as pool:
        parts = pool.map(run_case, cases)
    df = pd.DataFrame([r for p in parts for r in p])
    df.to_csv(RES / "r2_bounds.csv", index=False)
    out = []
    keys = ["study", "D", "q", "mode", "kappa", "lam", "method"]
    for k, g in df.groupby(keys, dropna=False):
        out.append(dict(zip(keys, [None if (isinstance(v, float) and np.isnan(v)) else v
                                   for v in k]),
                        units=int(len(g)),
                        late_pct=100 * float((g.late > 0).mean()),
                        empty_mask_pct=100 * float((g["empty"] > 0).mean()),
                        mean_cost=float(g.cost.mean())))
    meta = dict(history_bounds={str(q): list(history_bound(q)) for q in (0.9, 0.95, 0.99, 0.999)},
                exceed_nominal_bound_pct=100 * float(
                    (np.random.default_rng(1).lognormal(LN_MU, LN_SD, 200000) > 1).mean()))
    (RES / "r2_bounds.json").write_text(json.dumps(dict(meta=meta, rows=out), indent=2,
                                                   default=float))
    for e in out:
        print(e)


if __name__ == "__main__":
    main()
