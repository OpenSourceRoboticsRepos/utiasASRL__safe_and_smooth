"""Independent check of a sample of the noise study.

usage: study.py RESULTS.pkl OUT_DIR [per_cell] [challenge_setups] [starts]
"""

import json
import os
import sys

import numpy as np
import pandas as pd

from independent import Data, best_of, certificate_matrix, lift, scaled_min_eig
from poly_certificate.certificate import get_certificate, get_rho_and_lambdas
from poly_certificate.gauss_newton import gauss_newton
from poly_certificate.problem import Problem

KEYS = ["regularization", "sigma dist real"]


def make(setup, sigma, N=100, M=6):
    prob = Problem(N, 2, M, sigma_acc_est=0.2, sigma_dist_est=sigma)
    np.random.seed(setup)
    prob.generate_random(sigma_dist_real=sigma, sigma_acc_real=0.2)
    return prob


def solve(prob, init, prior):
    np.random.seed(init)
    return gauss_newton(prob.random_traj_init(prior), prob, regularization=prior)


def check(prior, sigma, setup, init):
    prob = make(setup, sigma)
    th, stats = solve(prob, init, prior)
    rho, lam = get_rho_and_lambdas(th, prob, regularization=prior)
    D = Data(prob, prior)
    H, g, c = certificate_matrix(D, th), lift(D, th), D.cost(th)
    return {
        "prior": prior, "sigma": sigma, "setup": setup, "init": init,
        "cost_repo": stats["cost"], "cost_own": c, "rho_repo": rho,
        "stationarity": np.linalg.norm(H @ g) / np.linalg.norm(H, 2) / np.linalg.norm(g),
        "stationarity_rows": np.max(np.abs(H @ g) / (np.abs(H) @ np.abs(g))),
        "eig_raw": np.linalg.eigvalsh(H)[0], "eig_scaled": scaled_min_eig(D, th),
        "ldl_1e-10": get_certificate(prob, rho, lam, regularization=prior, reg=1e-10),
        "ldl_1e-3": get_certificate(prob, rho, lam, regularization=prior, reg=1e-3),
    }


def main():
    res = pd.read_pickle(sys.argv[1])
    out = sys.argv[2]
    per_cell, n_ch, starts = [int(a) for a in (sys.argv[3:6] or (6, 6, 100))]
    res = res[res["cert value"].notna()].copy()
    res["cert"] = res["cert value"].astype(float) >= 0
    rows = []
    for _, df in res.groupby(KEYS + ["cert"]):
        pick = df.sample(min(per_cell, len(df)), random_state=0)
        for _, r in pick.iterrows():
            rows.append(check(r["regularization"], r["sigma dist real"], r["setup seed"], r["init seed"]))
            rows[-1]["cert_saved"] = float(r["cert value"])
    sample = pd.DataFrame(rows)
    sample.to_csv(os.path.join(out, "sample.csv"), index=False)

    # try to beat the best solution of the ten starts, whether certified or not
    ch = []
    for (prior, sigma), df in res.groupby(KEYS):
        if sigma not in (1e-3, 1.0, 10.0, 100.0):
            continue
        for certified in (True, False):
            has = df.groupby("setup seed").cert.any()
            seeds = has[has == certified].index[:n_ch]
            for s in seeds:
                d = df[df["setup seed"] == s]
                d = d[d.cert] if certified else d
                D = Data(make(s, sigma), prior)
                own = best_of(D, starts, seed=int(s))
                lo, hi = float(d.cost.min()), float(d.cost.max())
                ch.append({"prior": prior, "sigma": sigma, "setup": s, "certified": certified,
                           "repo_min": lo, "repo_max": hi, "own_best": own,
                           "gain": 1 - own / lo, "gain_worst": 1 - own / hi})
                print(ch[-1], flush=True)
    ch = pd.DataFrame(ch)
    ch.to_csv(os.path.join(out, "challenge.csv"), index=False)

    dec = sample["eig_scaled"] >= -1e-9
    ldl = sample["ldl_1e-10"] >= 0
    summary = {
        "sample": len(sample), "certified_in_sample": int(ldl.sum()),
        "agree_dense_ldl": float((dec == ldl).mean()),
        "max_stationarity": float(sample.stationarity.max()),
        "max_dual_gap_rel": float((sample.rho_repo + sample.cost_own).abs().div(sample.cost_own).max()),
        "max_cost_diff_rel": float((sample.cost_repo - sample.cost_own).abs().div(sample.cost_own).max()),
        "certified_with_reg_1e-3": int((sample["ldl_1e-3"] >= 0).sum()),
        "challenged_certified": int(ch.certified.sum()),
        "certified_beaten_1e-6": int((ch.certified & (ch.gain_worst > 1e-6)).sum()),
    }
    print(sample[dec != ldl].to_string())
    print(json.dumps(summary, indent=1))
    with open(os.path.join(out, "study.json"), "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
