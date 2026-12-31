# CLAUDE.md

Certified continuous-time range-only localization (RA-L 2023): a sparse Gauss-Newton solver for a trajectory from squared distances to known anchors, plus a linear-time certificate that the solution is globally optimal. Pure Python.

## Layout
- `poly_certificate/problem.py`: data, random setups, cost blocks `Q`, `R`. `utils/problem.py` is an identical copy.
- `poly_certificate/gauss_newton.py`: solver. `stats["time"]` counts the sparse solves, not matrix assembly.
- `poly_certificate/certificate.py`: `get_rho_and_lambdas` (dual variables), `get_certificate` (block LDL of H + reg*I; returns the smallest pivot, `-inf` if it fails; certified when >= 0). Default `REG = 1e-3` is absolute, while H scales with 1/sigma^2: use a small value (1e-10 as in `simulate_noise.py`) when the noise is large.
- `poly_certificate/decompositions.py`: dense and block LDL. `sdp_setup.py`: sparse H, for tests.
- `_scripts/`: `simulate_noise.py` (Figs. 4, 7), `simulate_time.py` (Fig. 5 left), `evaluate_real.py` (needs the unpublished UWB data in `_data/`), `plot_results.py`.
- `poly_matrix/`: submodule (empty without a recursive clone).

## Build and run
Local: `conda env create -f environment.yml`, then `pytest .`. Scripts must be started from the repository root; `-r DIR` sets the result folder, which must contain `simulation_noise/params.json`.

## Docker (replication)
```
docker build -f docker/Dockerfile.demo -t safe_and_smooth:demo .
mkdir -p out && docker run --rm --init -v "$PWD/out:/out" safe_and_smooth:demo      # 1 min, PASS/FAIL
```
- `docker/independent.py`: H, cost and optimiser written from the paper's equations.
- `docker/noise_study.sh OUT "1e-4 ... 1e2"`: authors' noise study, split by prior and noise (70 min on 2 cores).
- `docker/analyse.py OUT`: counts, tolerances, anchor shape, timing fit.
- `docker/study.py OUT/results.pkl OUT 8 12 100`: dense check and many-start challenge (8 min).
- The timing study to N = 1e6 needs 5.5 GB of memory and 40 min.
