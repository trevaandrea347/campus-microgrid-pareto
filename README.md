# Pareto-based multi-objective scheduling of a campus PV–battery microgrid

Code for the paper *"Pareto-Based Multi-Objective Optimisation of a Grid-Connected Campus
PV–Battery Microgrid for Techno-Economic Performance"* (A. Trevanna, University of Tsukuba,
Bachelor's Symposium, December 2026).

The code schedules a 100 MWh / 20 MW battery for the University of Tsukuba Central Area
using measured demand and PV profiles (TEMS, 2024), under a fixed tariff and JEPX
day-ahead prices. It maximises four objectives — self-sufficiency (f1), grid export (f2),
PV self-consumption (f3) and profit (f4) — as two bi-objective pairs (f1–f4, f2–f3), using
Advanced MOPSO (Zhang et al., 2020). Every result is checked against exact optima and
exact Pareto fronts computed by mixed-integer linear programming (PuLP + HiGHS).

The profit objective includes a battery degradation cost of 6.25 ¥ per kWh of charge plus
discharge throughput (`Config.C_DEG` in `mg_model.py`), i.e. C_inv / (2 · N_cyc · DoD)
with C_inv = 60,000 ¥/kWh (METI FY2030 target), N_cyc = 6,000 and DoD = 0.8 (PNNL, 2022).
Set `C_DEG=0.0` to reproduce the formulation without degradation.

Notes on the current version:

- **MOPSO archive capacity is 200** (`N_ARC` in `run_all.py`). Zhang et al. (2020) do not state
  an archive size for their microgrid case; their dispatch fronts kept up to 118 solutions.
  A capacity of 100 gives identical f1–f4 results and changes f2–f3 hypervolume by at most 0.02.
- **Stored PV is counted first.** Battery discharge to the load is drawn from the PV-origin
  energy pool first, in both the simulator (`mg_model.py`) and the MILP (`mg_lp.py`), so every
  MILP optimum and ε-constraint point reproduces exactly in the simulator.
- **Terminal SOC** is `e(T) >= e(0)` (50 %). `terminal_check.py` and `terminal_check2.py` show
  that `e(T) = e(0)` gives identical optima and fronts (`mg_lp.TERMINAL_EQ`).

## Repository structure

| File | Purpose |
|---|---|
| `mg_model.py` | Microgrid model: battery repair, terminal SOC, energy attribution, PV-only battery export, objectives |
| `mg_lp.py` | Exact MILP benchmark and ε-constraint Pareto fronts |
| `optimisers.py` | Single-objective PSO and Advanced MOPSO |
| `data_io.py` | Loaders for TEMS demand / PV and JEPX prices |
| `run_all.py` | Runs every scenario (8 days × 3 PV scales × 2 tariffs × 5 seeds, plus MILP) |
| `battery_size.py` | Battery-size sensitivity (25–200 MWh, exact MILP) |
| `year_analysis.py`, `year_summary.py`, `make_year_figure.py` | Exact results for every day of 2024 and the day-ahead forecast test |
| `seed_study.py`, `seed_summary.py` | 20-seed variability study of PSO and MOPSO |
| `cdeg_sweep.py`, `make_cdeg_figure.py` | Sensitivity of the f1–f4 trade-off to the degradation cost (exact MILP) |
| `make_mopso_tables.py` | MOPSO vs exact-front tables (Tables 6 and 10) with archive and front sizes |
| `make_maxf_time.py` | Hourly max-f1…f4 schedules, exact MILP vs PSO (SI Section G) |
| `make_si_figures.py`, `make_si.py` | Compact figures and assembly of the Supporting Information |
| `terminal_check.py`, `terminal_check2.py`, `terminal_check.json` | Terminal SOC check: `e(T) >= e(0)` vs `e(T) = e(0)` |
| `make_*.py` (others) | Tables (LaTeX) and figures for the paper |
| `test_model.py`, `test_opt.py` | Checks on synthetic data (model invariants, MILP = simulator) |
| `stored_results.zip` | Stored run results (JSON) used for the paper; unzip to get `results/`, `results_bsize/`, `results_cdeg/`, `results_seeds/`, `results_year/` |

## Installation

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

PuLP must be version 3.x (PuLP 4 changed its API).

## Quick check (no data needed)

```bash
python test_model.py
python test_opt.py
```

## Reproducing the paper

The tables and figures can be regenerated from the stored results without re-running
the optimisation. First unzip the stored results in the repository folder:

```bash
unzip stored_results.zip
```

Then:

```bash
python make_tables.py   --data DATA --jepx spot_2024.csv --results results > tables.tex
python make_figures.py  --results results --out figs
python make_dispatch_figures.py --data DATA --jepx spot_2024.csv --results results --out figs
python make_bsize_outputs.py results_bsize figs > bsize_rows.tex
python make_cdeg_figure.py results_cdeg figs
python make_mopso_tables.py results
python make_maxf_time.py DATA spot_2024.csv results figs
python seed_summary.py results_seeds results
python year_summary.py results_year && python make_year_figure.py results_year figs
```

To re-run everything (about 15 minutes on 2 cores):

```bash
python run_all.py --data DATA --jepx spot_2024.csv --out results --seeds 5
python battery_size.py --data DATA --jepx spot_2024.csv --out results_bsize
python cdeg_sweep.py   --data DATA --jepx spot_2024.csv --out results_cdeg
python seed_study.py   --data DATA --jepx spot_2024.csv --out results_seeds --seeds 20
python year_analysis.py --data DATA --jepx spot_2024.csv --out results_year
```

## Data

The input data are **not included** in this repository.

- **Campus demand and PV**: University of Tsukuba Electricity Monitoring System (TEMS).
  Expected layout: `DATA/demand/<Central Area substation folder>/YYYYMMDD.csv` (5-minute
  demand) and `DATA/es001/YYMMDD.csv`, `DATA/es060/YYMMDD.csv` (hourly room data).
  PV is read from point IDs 233 (ES060) and 173, 185 (ES001).
- **JEPX prices**: day-ahead spot market results for 2024 (`spot_2024.csv`), available from
  the Japan Electric Power Exchange (https://www.jepx.jp/). The Tokyo area price is used.

## Citation

If you use this code, please cite the paper above.

## License

MIT (see `LICENSE`).
