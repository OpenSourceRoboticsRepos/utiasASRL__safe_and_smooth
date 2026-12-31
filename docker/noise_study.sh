#!/bin/bash
# Authors' noise study (_scripts/simulate_noise.py), one run per prior and noise
# level, two at a time. Seeds are per setup, so the split changes no result.
# usage: noise_study.sh OUT_DIR "sigma sigma ..."
set -u
out=$1
export out
one() {
    d="$out/cells/$1_$2"
    [ -s "$d/done" ] && return
    mkdir -p "$d/simulation_noise"
    python - "$1" "$2" "$d" <<'PY'
import json, sys
prior, sigma, d = sys.argv[1:]
with open("_results/simulation_noise/params.json") as f:
    p = json.load(f)
p["regularization"], p["sigma_dist_real"] = [prior], [float(sigma)]
with open(d + "/simulation_noise/params.json", "w") as f:
    json.dump(p, f)
PY
    python _scripts/simulate_noise.py -r "$d" > "$d/stdout.txt" 2> "$d/stderr.txt" && date > "$d/done"
}
export -f one
for s in $2; do for p in constant-velocity zero-velocity no; do echo "$p $s"; done; done |
    xargs -P 2 -L 1 bash -c 'one "$0" "$1"'
