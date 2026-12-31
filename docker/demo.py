"""Short demo: a small part of the noise study plus an independent check."""

import json
import os
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np

from independent import Data, best_of, scaled_min_eig
from poly_certificate.certificate import get_certificate, get_rho_and_lambdas
from study import make, solve

PRIORS = ["no", "zero-velocity", "constant-velocity"]
SIGMAS = [1e-3, 1e-1, 10.0]
SETUPS = [0, 1, 86]  # 86: the authors' test setup with local minima
INITS = range(6)


def main():
    out = os.environ.get("OUT_DIR", ".")
    tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "_test"], capture_output=True, text=True)
    print("[demo] authors' tests:", tests.stdout.strip().splitlines()[-1])
    rows, agree, beaten = [], 0, 0
    for prior in PRIORS:
        for sigma in SIGMAS:
            for setup in SETUPS:
                prob = make(setup, sigma)
                D, sols = Data(prob, prior), []
                for init in INITS:
                    th, stats = solve(prob, init, prior)
                    if not stats["success"]:
                        continue
                    rho, lam = get_rho_and_lambdas(th, prob, regularization=prior)
                    cert = get_certificate(prob, rho, lam, regularization=prior, reg=1e-10) >= 0
                    agree += cert == (scaled_min_eig(D, th) >= -1e-9)
                    sols.append((prior, sigma, bool(cert), stats["cost"], prob.get_rmse(th[:, :2])))
                best = best_of(D, 15)
                beaten += sum(c and best < cost * (1 - 1e-6) for _, _, c, cost, _ in sols)
                rows += sols
            print(f"[demo] {prior:18s} sigma {sigma:g} done", flush=True)
    n, nc = len(rows), sum(r[2] for r in rows)
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True, layout="constrained")
    for ax, prior in zip(axs, PRIORS):
        for cert, color, marker, label in ((True, "#2a78d6", "o", "certified"), (False, "#e34948", "x", "not certified")):
            pts = np.array([(r[1], r[4]) for r in rows if r[0] == prior and r[2] == cert]).reshape(-1, 2)
            ax.scatter(pts[:, 0], pts[:, 1], c=color, marker=marker, label=label)
        ax.set(xscale="log", yscale="log", title=f"{prior} prior", xlabel="distance noise sigma")
    axs[0].set_ylabel("RMSE to true trajectory")
    axs[-1].legend()
    fig.savefig(os.path.join(out, "demo.png"), dpi=130)
    ok = tests.returncode == 0 and agree >= 0.98 * n and beaten == 0 and 0 < nc < n
    result = {"solutions": n, "certified": nc, "dense_check_agrees": int(agree), "certified_beaten": int(beaten)}
    with open(os.path.join(out, "demo.json"), "w") as f:
        json.dump(result, f)
    print("[demo]", result)
    print("[demo] RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
