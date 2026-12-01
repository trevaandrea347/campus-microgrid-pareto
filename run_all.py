"""
run_all.py — every optimisation run in the paper, from one place.

    python run_all.py --data /path/to/data --jepx spot_2024.csv --out results
    python run_all.py ... --seeds 10 --workers 4

Jobs (resumable: a job whose JSON already exists is skipped):
  lp_single : MILP max f1..f4                    days × α × tariff
  lp_front  : MILP ε-constraint front (21 pts)   days × α × tariff × pair
  pso       : single-objective PSO               days × α × tariff × f1..f4 × seeds
  mopso     : Advanced MOPSO                     days × α × tariff × pair × seeds
f2, f3 contain no price, so f2/f3 PSO and the f2–f3 MOPSO run only for T1
(identical for T2); make_tables.py reuses them.
"""
import argparse, json, os, time, itertools
from multiprocessing import Pool
import numpy as np

from data_io import DAYS, load_demand, load_pv, load_jepx
from mg_model import Config, simulate, objectives
from mg_lp import solve, eps_front
from optimisers import pso, mopso

ALPHAS = [200, 500, 1000]
TARIFFS = ["T1", "T2"]
PAIRS = [("f1", "f4"), ("f2", "f3")]
OPT = dict(encoding="net", write_back=True, seeded=True)   # see Sec. 4.1 of the paper
N_ARC = 200   # MOPSO archive capacity (Zhang et al. 2020 retain up to 118 solutions in their dispatch case)
CFG = dict(pv_only_bess_export=True, f3_mode="delivered", terminal_soc=True)
G = {}


def init(data, jepx):
    G["data"], G["J"] = data, load_jepx(jepx)


def inputs(day, alpha, tariff):
    PL = load_demand(os.path.join(G["data"], "demand"), day)
    PV = load_pv(G["data"], day, alpha)
    lam = 15.39 if tariff == "T1" else G["J"][day]
    return PL, PV, lam


def sched(pos, PL, PV, lam, cfg):
    c, g = np.maximum(pos, 0), np.maximum(-pos, 0)
    s = simulate(c, g, PL, PV, cfg)
    keep = ["c", "g", "P_buy", "P_sell_PV", "P_sell_BESS", "e"]
    return {k: np.round(s[k][0], 3).tolist() for k in keep}


def run(job):
    kind, day, alpha, tariff, extra, seed, path = job
    if os.path.exists(path):
        return path, 0.0
    t0 = time.time(); cfg = Config(**CFG)
    PL, PV, lam = inputs(day, alpha, tariff)
    rec = dict(kind=kind, day=day, alpha=alpha, tariff=tariff, extra=extra, seed=seed)
    if kind == "lp_single":
        for o in ["f1", "f2", "f3", "f4"]:
            r = solve(PL, PV, lam, cfg, o, time_limit=60)
            rec[o] = {k: r.get(k) for k in ["status", "f1", "f2", "f3", "f4"]}
    elif kind == "lp_front":
        rec["front"] = eps_front(PL, PV, lam, cfg, tuple(extra), n=21).tolist()
    elif kind == "pso":
        r = pso(PL, PV, lam, cfg, extra, seed=seed, **OPT)
        rec["F"] = r["F"].tolist(); rec["hist"] = r["hist"][::10].tolist()
        rec["sched"] = sched(r["pos"][None], PL, PV, lam, cfg)
    elif kind == "mopso":
        r = mopso(PL, PV, lam, cfg, tuple(extra), seed=seed, n_arc=N_ARC, **OPT)
        rec.update(F=r["F"].tolist(), fb=r["fb"], sp=r["sp"])
        rec["sched_fb"] = sched(r["pos"][r["fb"]][None], PL, PV, lam, cfg)
    rec["sec"] = round(time.time() - t0, 2)
    tmp = path + ".tmp"; json.dump(rec, open(tmp, "w")); os.replace(tmp, path)
    return path, rec["sec"]


def jobs(out, seeds):
    J = []
    for (_, day, _), a in itertools.product(DAYS, ALPHAS):
        for t in TARIFFS:
            J.append(("lp_single", day, a, t, None, None, f"{out}/lp_single_{day}_{a}_{t}.json"))
            for p in PAIRS:
                if p == ("f2", "f3") and t == "T2": continue
                J.append(("lp_front", day, a, t, list(p), None,
                          f"{out}/lp_front_{'-'.join(p)}_{day}_{a}_{t}.json"))
            for s in range(seeds):
                for o in ["f1", "f2", "f3", "f4"]:
                    if o in ("f2", "f3") and t == "T2": continue
                    J.append(("pso", day, a, t, o, s, f"{out}/pso_{o}_{day}_{a}_{t}_s{s}.json"))
                for p in PAIRS:
                    if p == ("f2", "f3") and t == "T2": continue
                    J.append(("mopso", day, a, t, list(p), s,
                              f"{out}/mopso_{'-'.join(p)}_{day}_{a}_{t}_s{s}.json"))
    # cheap first so partial results are useful
    order = {"lp_single": 0, "lp_front": 1, "pso": 2, "mopso": 3}
    return sorted(J, key=lambda j: (order[j[0]], j[5] or 0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with demand/ and es001/ es060/ (or hourly_es*/)")
    ap.add_argument("--jepx", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    todo = [j for j in jobs(a.out, a.seeds) if not os.path.exists(j[-1])]
    print(f"{len(todo)} jobs to run", flush=True)
    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.data, a.jepx)) as pool:
        for i, (p, sec) in enumerate(pool.imap_unordered(run, todo), 1):
            if i % 20 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}  {time.time()-t0:.0f}s  last {os.path.basename(p)}", flush=True)
