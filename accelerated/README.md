# Accelerated two-phase method

This folder contains the implementation of the accelerated two-phase method for computing Kalai-Smorodinsky (KS) solutions of bi-objective combinatorial optimization problems, together with the scripts used for the computational experiments of the revised manuscript. The code of the original experiments is in `../bokp` and `../bostp`.

## Contents

| File | Purpose |
|---|---|
| `twophase.py` | Two-phase method, independent of the solver: Phase I by bisection or by the alternating step of Algorithm 1; Phase II by bisection, interpolation (Proposition 6) or alternation of the two (Theorem 6); tightened Phase II interval (Proposition 7); dominance test (Proposition 8). |
| `solvers.py` | MILP oracles for BOKP and BOSTP built with `python-mip`, reference points, and the direct weighted Tchebycheff program of Section 5.3. |
| `campaign.py` | Instance generation and experiment runner; writes one CSV row per instance and resumes from an existing CSV. |
| `check_instances.py` | Rebuilds recorded instances from their seeds and compares the reference points and the KS point. |
| `paper_tables.py` | Rows of Tables 3 to 10 from the recorded results; no solver needed. |
| `table4_bokp.py`, `table6_bostp.py` | PF and Maxmin points on the BOKP instances; NF and Minmax points on the BOSTP instances. |
| `trace_bostp.py`, `grb_oracle.py` | Both versions of the two-phase method on selected BOSTP instances, with a record of every Phase II subproblem. |
| `tables.py` | LaTeX tables and summary statistics from a campaign CSV. |
| `oracles.py` | Exact dynamic-programming oracle for small BOKP instances. |
| `run.py`, `cmp.py`, `weighted.py` | Comparison of the variants on small BOKP instances, checked against the KS points obtained by enumerating the Pareto front. |
| `scaling.py`, `classify.py` | Numerical behaviour of the direct Tchebycheff program as the coefficients grow, and classification of its disagreements with the two-phase method. |
| `bottleneck.py`, `bottleneck_bench.py` | Min-sum and min-bottleneck spanning tree, a problem class in which every subproblem is polynomial. |
| `check_prop9.py` | Checks of the uniform-matroid family of Proposition 9 (pure Python). |
| `progress.py`, `check_gurobi.py` | Progress of a running campaign; diagnosis of the Gurobi installation used by `python-mip`. |
| `bokp.csv`, `grand3.csv`, `bostp.csv`, `bottleneck.csv` | Recorded results: 600 BOKP instances with n = 50 to 1000; 80 BOKP instances with n = 2000, 4000 and 8000; 62 BOSTP instances; bottleneck spanning tree. |
| `table4_bokp.jsonl`, `table6_bostp.jsonl` | Recorded points and statuses of the selection criteria. |
| `trace_disagree.jsonl` | The three BOSTP instances on which the two versions differ, solved again. |

## Tables of the paper

`python3 paper_tables.py N` prints Table N from the recorded file (`all` for every table). The last column gives the command that solves the instances again; it needs Gurobi, writes to a new file, and its running times depend on the machine.

| Table | Data file | Table from the data | Solving again |
|---|---|---|---|
| 3 | `bokp.csv` | `python3 paper_tables.py 3` | `python3 campaign.py bokp --seeds-from bokp.csv --out new_bokp.csv` |
| 4 | `table4_bokp.jsonl` | `python3 paper_tables.py 4` | `python3 table4_bokp.py bokp.csv new_table4.jsonl` |
| 5 | `bostp.csv` | `python3 paper_tables.py 5` | `python3 campaign.py bostp --seeds-from bostp.csv --out new_bostp.csv` |
| 6 | `table6_bostp.jsonl` | `python3 paper_tables.py 6` | `python3 table6_bostp.py new_table6.jsonl` |
| 7 | `bokp.csv` | `python3 paper_tables.py 7` | as Table 3 |
| 8 | `grand3.csv` | `python3 paper_tables.py 8` | `python3 campaign.py bokp --seeds-from grand3.csv --tl 900 --out new_grand3.csv` |
| 9 | `bostp.csv` | `python3 paper_tables.py 9` | as Table 5 |
| 10 | `bottleneck.csv` | `python3 paper_tables.py 10` | `python3 bottleneck_bench.py --out new_bottleneck.csv` |

`bostp.csv` records the KS point returned by the baseline. On the instance n = 120, p = 0.7, rep = 0, that point, (4142, 4711), is dominated by (4142, 4712), obtained when the instance was solved again (`trace_disagree.jsonl`); Table 6 uses the latter. Table 9 is computed from column `d_ok`, which compares the direct program with the recorded point; the direct program also returned (4142, 4711), so this instance is counted as an agreement.

## Instances and seeds

Each instance is determined by the `seed` column of the CSV files. `campaign.py --seeds-from FILE` runs on the recorded instances, and `check_instances.py` verifies that they are rebuilt identically:

```bash
python3 check_instances.py bostp.csv --no-ks   # reference points, no MILP solver used
python3 check_instances.py bokp.csv --reps 3   # with the KS point
```

The recorded seeds were drawn with Python's `hash()`, whose value for strings changes from one process to the next unless `PYTHONHASHSEED` is set. New runs use a rule based on SHA-256 (`instance_seed` in `campaign.py`), which is the same in every process; without `--seeds-from`, `campaign.py` therefore generates new instances, not the recorded ones. The instances of `bottleneck.csv` come from a single generator with seed 11, the default of `bottleneck_bench.py`.

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy networkx mip
pip install gurobipy   # Tables 4 and 6 and the traces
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

Full campaigns on new instances:

```bash
python3 campaign.py bokp  --out new_bokp.csv  --tl 600
python3 campaign.py bostp --out new_bostp.csv --tl 600
```

Options: `--sizes` and `--reps` select a subset of the instances, `--tl` is the time limit of each MILP in seconds, `--no-direct` omits the direct Tchebycheff program, `--p2mode` selects the Phase II step (`hybrid`, the default, `falsi` or `bisect`), and `--seed` fixes the base seed, so that the same command always generates the same instances. Rerunning a command skips the instances already in the CSV.

LaTeX tables with summary figures and consistency checks:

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
