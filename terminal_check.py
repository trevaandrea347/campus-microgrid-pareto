"""Terminal SOC check: e(T) >= e(0) (paper) vs e(T) = e(0), MILP, all cases."""
import json, itertools, sys, numpy as np
import mg_lp, run_all
from mg_model import Config
from data_io import DAYS
from make_tables import hv_ratio
run_all.init(sys.argv[1], sys.argv[2])
cfg = Config(**run_all.CFG)
out = []
for (season, day, wd), a, t in itertools.product(DAYS, [200, 500, 1000], ["T1", "T2"]):
    PL, PV, lam = run_all.inputs(day, a, t)
    rec = dict(day=day, alpha=a, tariff=t)
    for mode in ["ge", "eq"]:
        mg_lp.TERMINAL_EQ = (mode == "eq")
        for o in ["f1", "f2", "f3", "f4"]:
            if o in ("f2", "f3") and t == "T2": continue
            r = mg_lp.solve(PL, PV, lam, cfg, o)
            rec[f"{mode}_{o}"] = {k: r[k] for k in ["f1", "f2", "f3", "f4"]}
            rec[f"{mode}_{o}_eT"] = r["e"][-1] / cfg.E_CAP
        for p in [("f1", "f4"), ("f2", "f3")]:
            if p == ("f2", "f3") and t == "T2": continue
            rec[f"{mode}_front_{p[0]}{p[1]}"] = mg_lp.eps_front(PL, PV, lam, cfg, p, 21).tolist()
    out.append(rec)
    print(day, a, t, flush=True)
json.dump(out, open("terminal_check.json", "w"))
