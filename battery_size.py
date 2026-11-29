"""battery_size.py — exact (MILP) battery-size sensitivity at alpha=200.
E in {25,50,100,200} MWh with P = E/5 (same C-rate as the base 100 MWh/20 MW).
    python battery_size.py --data DATA --jepx spot_2024.csv --out results_bsize
"""
import argparse, json, os
import numpy as np
from data_io import DAYS, load_demand, load_pv, load_jepx
from mg_model import Config
from mg_lp import solve, eps_front

SIZES = [25, 50, 100, 200]
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--jepx", required=True)
    ap.add_argument("--out", default="results_bsize"); ap.add_argument("--alpha", type=int, default=200)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); J = load_jepx(a.jepx)
    for E in SIZES:
        cfg = Config(E_CAP=E * 1000.0, P_BAT=E * 200.0, pv_only_bess_export=True, f3_mode="delivered")
        for s, d, k in DAYS:
            fn = f"{a.out}/bsize_{E}_{d}_{a.alpha}.json"
            if os.path.exists(fn): continue
            PL = load_demand(os.path.join(a.data, "demand"), d); PV = load_pv(a.data, d, a.alpha)
            rec = dict(E=E, day=d, alpha=a.alpha)
            for t in ["T1", "T2"]:
                lam = 15.39 if t == "T1" else J[d]
                for o in ["f1", "f3", "f4"]:
                    r = solve(PL, PV, lam, cfg, o, time_limit=60)
                    rec[f"{t}_max{o}"] = {kk: r[kk] for kk in ["f1", "f2", "f3", "f4"]}
            rec["front_T1"] = eps_front(PL, PV, 15.39, cfg, ("f1", "f4"), n=21).tolist()
            rec["front_T2"] = eps_front(PL, PV, J[d], cfg, ("f1", "f4"), n=21).tolist()
            json.dump(rec, open(fn, "w"))
            print(E, d, flush=True)
