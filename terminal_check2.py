import json, sys, numpy as np, mg_lp, run_all
from mg_model import Config
run_all.init(sys.argv[1], sys.argv[2]); cfg=Config(**run_all.CFG)
D=json.load(open("terminal_check.json")); worst=0; out=[]
for r in D:
    if "ge_front_f2f3" not in r: continue
    PL,PV,lam=run_all.inputs(r["day"],r["alpha"],"T1")
    pts=np.vstack([r["ge_front_f2f3"],r["eq_front_f2f3"]])
    for f2 in np.unique(np.round(pts[:,0],3)):
        v={}
        for mode in ["ge","eq"]:
            mg_lp.TERMINAL_EQ=(mode=="eq")
            s=mg_lp.solve(PL,PV,lam,cfg,"f3",constraints=[("f2",f2-1e-6*max(1,f2))],tiebreak=0,gap=1e-9)
            v[mode]=s["f3"] if s["status"]=="Optimal" else np.nan
        d=(v["ge"]-v["eq"])/max(PV.sum(),1)
        worst=max(worst,abs(d)); out.append((r["day"],r["alpha"],f2,v["ge"],v["eq"]))
    print(r["day"],r["alpha"],"worst so far",worst,flush=True)
json.dump(out,open("terminal_check2.json","w"))
