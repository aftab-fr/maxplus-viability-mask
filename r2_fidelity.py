"""
Fidelity of explanation-only surrogates (second revision, R2-M3).

The first-revision surrogate (explain_audit.py) used the slack and remaining
jobs together with hour, forecast PV and two price ratios, which are also
inputs of the policy. Here the depth-3 tree is refitted on feature sets that
contain only quantities the explanation module reports:

  expl    : slack, remaining jobs, contrast
  expl+pv : slack, remaining jobs, contrast, forecast PV now
  full    : the six features of the first revision (for reference)
  full+c  : the six features plus the contrast

contrast = re-optimized forecast day cost if the next job is released now
           minus the best re-optimized forecast day cost if it waits
           (item 4 of Section 5.3; negative = releasing now is cheaper).

Decisions: every non-forced epoch of the masked agent (10 seeds) on 2020 and
2023 (sigma = 0.15); the tree is fitted on one year and scored on the other.
Output: results/r2_fidelity.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

from baselines import ScheduleSpace
from data_loader import HourlyDataset
from evaluate import day_forecast, load_model
from explain_audit import features
from factory_env import FactoryMicrogridEnv, grid_cost, T_HORIZON

RES = Path("results")
SIGMA = 0.15
SEEDS = tuple(range(10))


def contrast(space, C, prefix, t):
    k = len(prefix)
    ok = np.ones(len(space.S), bool)
    if k:
        ok &= (space.S[:, :k] == np.array(prefix)).all(axis=1)
    now = ok & (space.S[:, k] == t)
    later = ok & (space.S[:, k] > t)
    if not now.any() or not later.any():
        return np.nan
    return float(C[now].min() - C[later].min())


def trace(model, space, solar, price, fc):
    C = grid_cost(space.L, fc, price)
    env = FactoryMicrogridEnv(stochastic=False, feasibility="mask")
    env.set_day(solar, price, fc)
    obs, _ = env.reset()
    rows, done, prefix = [], False, []
    while not done:
        mk = env.action_mask()
        a, _ = model.predict(obs, action_masks=mk, deterministic=True)
        if mk.all() and env.remaining > 0:
            f = features(env)
            f["contrast"] = contrast(space, C, prefix, env.hour)
            f["action"] = int(a)
            rows.append(f)
        if int(a) == 1 and env.remaining > 0:
            prefix.append(env.hour)
        obs, _, done, _, _ = env.step(int(a))
    return rows


def main():
    space = ScheduleSpace()
    models = {s: load_model("mask", s) for s in SEEDS}
    traces = {}
    for year in (2020, 2023):
        ds = HourlyDataset(f"data/merged_hourly_{year}.csv", verbose=False)
        rows = []
        for i, d in enumerate(ds.dates):
            solar, price = (np.asarray(a, float) for a in ds.get_day(d))
            fc = day_forecast(solar, SIGMA, year, i)
            for s, m in models.items():
                for r in trace(m, space, solar, price, fc):
                    r["seed"] = s
                    rows.append(r)
        traces[year] = pd.DataFrame(rows).dropna(subset=["contrast"])
        print(year, len(traces[year]), flush=True)

    sets = {"expl": ["slack", "remaining", "contrast"],
            "expl+pv": ["slack", "remaining", "contrast", "pv_now"],
            "full": ["hour", "remaining", "slack", "pv_now", "price_ratio", "price_vs_min6"],
            "full+c": ["hour", "remaining", "slack", "pv_now", "price_ratio",
                       "price_vs_min6", "contrast"],
            "slack_only": ["slack", "remaining"]}
    out = {}
    for name, feats in sets.items():
        acc = []
        for tr, te in ((2020, 2023), (2023, 2020)):
            A, B = traces[tr], traces[te]
            clf = DecisionTreeClassifier(max_depth=3, random_state=0).fit(A[feats], A.action)
            acc.append(100 * float((clf.predict(B[feats]) == B.action).mean()))
            if tr == 2020:
                out[f"{name}_tree"] = export_text(clf, feature_names=feats)
        out[name] = dict(acc_min=min(acc), acc_max=max(acc))
    maj = [100 * float(max(traces[y].action.mean(), 1 - traces[y].action.mean()))
           for y in (2020, 2023)]
    out["majority"] = dict(acc_min=min(maj), acc_max=max(maj))
    # how often does the agent follow the sign of the contrast?
    allr = pd.concat(traces.values())
    follow = ((allr.contrast < 0) & (allr.action == 1)) | ((allr.contrast > 0) & (allr.action == 0))
    tie = allr.contrast.abs() < 1e-9
    out["follows_contrast_pct"] = 100 * float(follow[~tie].mean())
    out["contrast_ties_pct"] = 100 * float(tie.mean())
    out["n_decisions"] = int(len(allr))
    (RES / "r2_fidelity.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if not k.endswith("_tree")}, indent=1))


if __name__ == "__main__":
    main()
