# Accelerated two-phase method

This folder contains the implementation of the accelerated two-phase method for computing Kalai-Smorodinsky (KS) solutions of bi-objective combinatorial optimization problems, together with the scripts used for the computational experiments of the revised manuscript. The code of the original experiments is in `../bokp` and `../bostp`.

## Contents

| File | Purpose |
|---|---|
| `twophase.py` | Two-phase method, independent of the solver: Phase I by bisection or by the alternating step of Algorithm 1; Phase II by bisection, interpolation (Proposition 6) or alternation of the two (Theorem 6); tightened Phase II interval (Proposition 7); dominance test (Proposition 8). |
| `solvers.py` | MILP oracles for BOKP and BOSTP built with `python-mip`, reference points, and the direct weighted Tchebycheff program of Section 5.3. |
| `campaign.py` | Instance generation and experiment runner; writes one CSV row per instance and resumes from an existing CSV. |
| `tables.py` | LaTeX tables and summary statistics from a campaign CSV. |
| `oracles.py` | Exact dynamic-programming oracle for small BOKP instances. |
| `run.py`, `cmp.py`, `weighted.py` | Comparison of the variants on small BOKP instances, checked against the KS points obtained by enumerating the Pareto front. |
| `scaling.py`, `classify.py` | Numerical behaviour of the direct Tchebycheff program as the coefficients grow, and classification of its disagreements with the two-phase method. |
| `bottleneck.py`, `bottleneck_bench.py` | Min-sum and min-bottleneck spanning tree, a problem class in which every subproblem is polynomial. |
| `check_prop9.py` | Checks of the uniform-matroid family of Proposition 9 (pure Python). |
| `progress.py`, `check_gurobi.py` | Progress of a running campaign; diagnosis of the Gurobi installation used by `python-mip`. |
| `grand3.csv`, `bostp.csv`, `bottleneck.csv` | Recorded results: BOKP with n = 2000, 4000 and 8000; 62 BOSTP instances; bottleneck spanning tree. |

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy networkx mip
```

`python-mip` includes CBC. To use Gurobi, install it with a valid licence and set

```bash
export KS_SOLVER=GUROBI
```

`python3 check_gurobi.py` reports why `python-mip` does not find Gurobi, if that is the case. CBC is adequate for BOKP up to about n = 150; the full BOKP campaign requires Gurobi.

## Quick check without a MILP solver

```bash
python3 run.py 2        # every variant returns the KS point of the enumerated front
python3 check_prop9.py  # Proposition 9
```

## Experiments

A short test run:

```bash
python3 campaign.py bokp  --out test.csv  --sizes 50 100 --reps 2 --tl 60
python3 campaign.py bostp --out test2.csv --sizes 40 --reps 1 --tl 120
python3 tables.py test.csv --problem bokp
```

The full campaigns:

```bash
python3 campaign.py bokp  --out bokp.csv  --tl 600
python3 campaign.py bostp --out bostp.csv --tl 600
```

Options: `--sizes` and `--reps` select a subset of the instances, `--tl` is the time limit of each MILP in seconds, `--no-direct` omits the direct Tchebycheff program, `--p2mode` selects the Phase II step (`hybrid`, the default, `falsi` or `bisect`), and `--seed` fixes the base seed, so that the same command always generates the same instances. Rerunning a command skips the instances already in the CSV.

Tables:

```bash
python3 tables.py bokp.csv  --problem bokp           > table_bokp.tex
python3 tables.py bostp.csv --problem bostp          > table_bostp.tex
python3 tables.py bokp.csv  --problem bokp  --direct > table_direct_bokp.tex
```

`tables.py` also prints to standard error the summary figures quoted in Section 5, and two consistency checks: the accelerated method must return the same KS point as the baseline on every instance, and the direct program must return the same KS point as the two-phase method.

## Remarks

- Reference points are computed by two lexicographic solves rather than by the single weighted sum of Lemma 1. For n = 1000 the weight of Lemma 1 is of the order of 1e-9, below the tolerances of MILP solvers; both approaches give the same point.
- By default, F(alpha) uses objectives normalized by P_max and Q_max (`KS_SCALE_INVARIANT=1`). This returns the same KS points as the formulation of the manuscript and is numerically more robust when P_max and Q_max differ by orders of magnitude. Set `KS_SCALE_INVARIANT=0` to use the formulation of the manuscript.
- Measured on 120 instances, the mean number of Phase II calls is 6.39 for bisection, 4.73 for pure interpolation and 5.46 for the alternating step; the worst cases are 11, 12 and 10. Only the alternating step keeps the logarithmic bound of Theorem 6, which is why it is the default.
