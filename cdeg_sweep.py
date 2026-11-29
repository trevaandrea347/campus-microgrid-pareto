"""cdeg_sweep.py — exact (MILP) sensitivity of the f1–f4 trade-off to the
degradation cost c_deg (¥/kWh of charge + discharge throughput).
    python cdeg_sweep.py --data DATA --jepx spot_2024.csv --out results_cdeg
"""
import argparse, json, os
from data_io import DAYS, load_demand, load_pv, load_jepx
from mg_model import Config
from mg_lp import solve

CDEGS = [0.0, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.25, 8.0, 10.0]
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--jepx", required=True)
    ap.add_argument("--out", default="results_cdeg")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); J = load_jepx(a.jepx)
    for alpha in [200, 500, 1000]:
        for s, d, k in DAYS:
            fn = f"{a.out}/cdeg_{d}_{alpha}.json"
            if os.path.exists(fn): continue
            PL = load_demand(os.path.join(a.data, "demand"), d); PV = load_pv(a.data, d, alpha)
            rec = dict(day=d, alpha=alpha, rows=[])
            for cd in CDEGS:
                cfg = Config(pv_only_bess_export=True, f3_mode="delivered", C_DEG=cd)
                for t in ["T1", "T2"]:
                    lam = 15.39 if t == "T1" else J[d]
                    r1 = solve(PL, PV, lam, cfg, "f1"); r4 = solve(PL, PV, lam, cfg, "f4")
                    rec["rows"].append(dict(cdeg=cd, tariff=t, maxf1=r1["f1"], f4_at_maxf1=r1["f4"],
                                            maxf4=r4["f4"], f1_at_maxf4=r4["f1"],
                                            thr_maxf4=float(r4["c"].sum() + r4["g"].sum()),
                                            thr_maxf1=float(r1["c"].sum() + r1["g"].sum())))
            json.dump(rec, open(fn, "w")); print(alpha, d, flush=True)
