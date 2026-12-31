"""Counts, tolerances, anchor shape and timing fits from the saved results.

usage: analyse.py DIR   (DIR/cells/*/simulation_noise/results.pkl, DIR/simulation_time.pkl)
"""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

from study import make

KEYS = ["regularization", "sigma dist real"]


def confusion(df, tol=None):
    """tol=None: the authors' label (saved); otherwise relabel with that tolerance."""
    cert = df["cert value"].astype(float) >= 0
    if tol is None:
        best = df.solution == "global"
    else:
        lo = df.groupby(KEYS + ["setup seed"]).cost.transform("min")
        best = (df.cost - lo) / lo < tol
    c = {"tp": int((cert & best).sum()), "fp": int((cert & ~best).sum()),
         "tn": int((~cert & ~best).sum()), "fn": int((~cert & best).sum())}
    n, unc = sum(c.values()), c["tn"] + c["fn"]
    c.update(n=n, tp_frac=round(c["tp"] / max(n, 1), 4), fn_of_uncert=round(c["fn"] / max(unc, 1), 4))
    return c


def main():
    root = sys.argv[1]
    files = sorted(glob.glob(os.path.join(root, "cells/*/simulation_noise/results.pkl")))
    res = pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)
    res.to_pickle(os.path.join(root, "results.pkl"))
    ok = res[res["cert value"].notna()].copy()
    ok["cost"] = ok.cost.astype(float)
    ok["c"] = ok["cert value"].astype(float) >= 0
    group = ok.groupby(KEYS + ["setup seed"]).c
    # authors' filter: drop a setup if all ten starts are uncertified
    uncertified = (~ok.c).groupby([ok[k] for k in KEYS + ["setup seed"]]).transform("sum")
    kept = ok[uncertified < 10]
    out = {"files": len(files), "rows": len(res), "not_converged": int(len(res) - len(ok)),
           "not_converged_by_cell": {str(k): int(v) for k, v in res[res["cert value"].isna()].groupby(KEYS).size().items()},
           "setups_never_certified": {str(k): int(v) for k, v in (~group.any()).groupby(level=[0, 1]).sum().items() if v},
           "authors_filter": confusion(kept), "no_filter": confusion(ok)}
    for name, df in (("filter", kept), ("all", ok)):
        out[f"by_cell_{name}"] = {str(k): confusion(g) for k, g in df.groupby(KEYS)}
        out[f"by_prior_{name}"] = {k: confusion(g) for k, g in df.groupby(KEYS[0])}
        out[f"by_noise_{name}"] = {str(k): confusion(g) for k, g in df.groupby(KEYS[1])}
        out[f"by_tolerance_{name}"] = {str(t): confusion(df, t) for t in (1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1)}

    aspect = {}
    for s in range(100):
        a = make(s, 1e-3).anchors
        sv = np.linalg.svd(a - a.mean(0), compute_uv=False)
        aspect[s] = sv[-1] / sv[0]
    cv = ok[(ok.regularization == "constant-velocity") & (ok["sigma dist real"] == 1e-3)]
    nloc = (cv.solution == "local").groupby(cv["setup seed"]).sum()
    bad = [int(s) for s in nloc.index[nloc > 0]]
    out["collinear"] = {
        "setups_with_local": {s: int(nloc[s]) for s in bad},
        "aspect_local": {s: round(float(aspect[s]), 4) for s in bad},
        "median_aspect_local": float(np.median([aspect[s] for s in bad])) if bad else None,
        "median_aspect_other": float(np.median([v for s, v in aspect.items() if s not in bad])),
        "rank_of_local_aspects": [int(sorted(aspect.values()).index(aspect[s])) + 1 for s in bad],
    }
    tf = os.path.join(root, "simulation_time.pkl")
    if os.path.exists(tf):
        t = pd.read_pickle(tf)
        t = t.pivot_table(index="N", columns="method", values="time", aggfunc="first").astype(float)
        print(t.to_string())
        big = t[t.index >= 1000]
        out["timing_exponent_N>=1000"] = {
            m: float(np.polyfit(np.log(big.index.astype(float)), np.log(big[m]), 1)[0]) for m in t}
        out["certificate_over_solve"] = {int(n): round(r, 2) for n, r in (t.certificate / t.solve).items()}
    with open(os.path.join(root, "analysis.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
