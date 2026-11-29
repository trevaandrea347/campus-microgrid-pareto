"""
year_analysis.py — exact (MILP) results for all 366 days of 2024, and a
day-ahead forecast-error test (no perfect foresight).

For every day d and PV scale alpha:
  * exact max f1, max f4 (T1, T2) with tie-breaks, giving the width of the
    f1–f4 trade-off:  df1 = f1(max f1) − f1(max f4),  df4 = f4(max f4) − f4(max f1)
  * exact max f3 and f2* (f2–f3 extremes)
  * forecast test (Tariff 2): schedules optimised on a naive day-ahead
    forecast — load of the same weekday one week earlier (d−7), PV of the
    previous day (d−1) — then applied to the actual day through the
    simulator (repair keeps them feasible); realised f1/f4 compared with
    the perfect-foresight optimum.

    python year_analysis.py --data DATA --jepx spot_2024.csv --out results_year --workers 2
"""
import argparse, json, os, datetime as dt
from multiprocessing import Pool
import numpy as np
from data_io import load_demand, load_pv, load_jepx
from mg_model import Config, simulate, objectives
from mg_lp import solve

CFG = dict(pv_only_bess_export=True, f3_mode="delivered", terminal_soc=True)
G = {}


def init(data, jepx):
    G["data"], G["J"] = data, load_jepx(jepx)


def day_str(d): return d.strftime("%Y%m%d")


def run(args):
    d, alpha, out = args
    fn = f"{out}/year_{day_str(d)}_{alpha}.json"
    if os.path.exists(fn): return fn
    cfg = Config(**CFG); dem = os.path.join(G["data"], "demand")
    ds = day_str(d)
    PL = load_demand(dem, ds); PV = load_pv(G["data"], ds, alpha); lamT2 = G["J"][ds]
    rec = dict(day=ds, alpha=alpha, weekday=d.weekday(), PV=float(PV.sum()), load=float(PL.sum()))
    for t, lam in [("T1", 15.39), ("T2", lamT2)]:
        r1 = solve(PL, PV, lam, cfg, "f1", time_limit=30)
        # lexicographic: best f4 among the max-f1 schedules (end of the exact front)
        r1 = solve(PL, PV, lam, cfg, "f4", constraints=[("f1", r1["f1"] - 1e-7)], time_limit=30)
        r4 = solve(PL, PV, lam, cfg, "f4", time_limit=30)
        rec[t] = dict(maxf1=r1["f1"], f4_at_maxf1=r1["f4"], maxf4=r4["f4"], f1_at_maxf4=r4["f1"])
    r3 = solve(PL, PV, 15.39, cfg, "f3", time_limit=30)
    r2 = solve(PL, PV, 15.39, cfg, "f2", time_limit=30)
    rec["f23"] = dict(maxf3=r3["f3"], f2_at_maxf3=r3["f2"], maxf2=r2["f2"], f3_at_maxf2=r2["f3"])
    # ---- day-ahead forecast test (Tariff 2) ----
    dl, dp = day_str(d - dt.timedelta(days=7)), day_str(d - dt.timedelta(days=1))
    try:
        PLf = load_demand(dem, dl); PVf = load_pv(G["data"], dp, alpha)
        fc = {}
        for obj in ["f1", "f4"]:
            rf = solve(PLf, PVf, lamT2, cfg, obj, time_limit=30)
            s = simulate(rf["c"], rf["g"], PL, PV, cfg)
            f = objectives(s, PL, PV, lamT2, cfg)
            fc[obj] = dict(f1=float(f[0][0]), f4=float(f[3][0]))
        rec["forecast_T2"] = fc
        rec["forecast_err"] = dict(load_mape=float(np.mean(np.abs(PLf - PL) / PL)),
                                   pv_nmae=float(np.abs(PVf - PV).sum() / max(PV.sum(), 1e-9)))
    except Exception as e:
        rec["forecast_T2"] = None; rec["forecast_note"] = str(e)
    json.dump(rec, open(fn, "w"))
    return fn


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--jepx", required=True)
    ap.add_argument("--out", default="results_year"); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--alphas", default="200,500,1000")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    days = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(366)]
    jobs = [(d, al, a.out) for al in map(int, a.alphas.split(",")) for d in days]
    with Pool(a.workers, initializer=init, initargs=(a.data, a.jepx)) as p:
        for i, _ in enumerate(p.imap_unordered(run, jobs), 1):
            if i % 50 == 0: print(i, "/", len(jobs), flush=True)
    print("done")
