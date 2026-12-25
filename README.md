# ks-solution-boco

Source code, instances, and comparison scripts for computing Kalai-Smorodinsky (KS) solutions of the Bi-Objective Knapsack Problem (`bokp/`) and the Bi-Objective Spanning Tree Problem (`bostp/`).

## Requirements

- Python 3.11+ for `bokp/`, Python 3.10+ for `bostp/`.
- Gurobi solver via `gurobipy`: version `13.0.3` for `bokp/` (required), version `>=11.0` for `bostp/` (optional, used by Phase II and the comparison scripts). You need a valid Gurobi license (a free academic license from https://www.gurobi.com works) to run any Gurobi-based step.
- `networkx>=3.2` for `bostp/`.
- `pytest>=8.0` to run the tests (optional).

## How to run

Knapsack (BOKP), one small instance (n=50):
```bash
cd bokp
python -m pip install -e '.[dev]'
python -m bokp_ks --ns 50 --output results_demo --instances-per-n 1
```
Input: reuses the saved instance `results_30_instances_20261017/instances/bokp_n0050_i001.json`
(generated with base seed `20261017` if not already present).
Result: `results_demo/instance_results/bokp_n0050_i001.json`, field `final_ks_points`.

Spanning tree (BOSTP), one small instance (n=80, p=0.3):
```bash
cd bostp
python -m pip install -e '.[dev]'
python -m bostp.cli full --master-seed 12345 --sizes 80 --probabilities 0.3 --instances-per-pair 1 --output results_demo
```
Input: generates instance `bostp_n0080_p03_i001` (master seed `12345`, same as
`results_corrected_stage1/`) under `results_demo/<timestamp>/data/instances/`.
Result: `results_demo/<timestamp>/checkpoints/bostp_n0080_p03_i001.json`, field `final_ks_points`.

## Accelerated two-phase method (`accelerated/`)

Solver-independent implementation of the two-phase method with the accelerations of the revised manuscript, together with the experiment campaign that produces its tables.

- `twophase.py`: Phase I (bisection, secant, alternating secant and bisection) and Phase II (bisection, interpolation, alternating), the tightened Phase II interval and the dominance test that can skip the second Phase II search.
- `solvers.py`: MILP oracles for BOKP and BOSTP (`python-mip`, CBC or Gurobi), reference points and the direct Tchebycheff scalarization.
- `campaign.py`, `tables.py`: resumable campaign (CSV) and LaTeX tables; `bokp.csv`, `grand3.csv`, `bostp.csv` are the recorded results.
- `oracles.py`, `run.py`, `cmp.py`, `weighted.py`: exact dynamic-programming oracle and checks of every variant against brute force on small BOKP instances (NumPy only).
- `bottleneck.py`, `bottleneck_bench.py`, `scaling.py`, `classify.py`: further experiments.
- `check_prop9.py`: self-contained check of the matroid family of Proposition 9 (pure Python).

Quick check without a MILP solver:
```bash
cd accelerated
pip install numpy
python3 run.py 2        # every variant must return the brute-force KS point
python3 check_prop9.py  # Proposition 9 checks
```
Full campaign: see `accelerated/README.md`.
