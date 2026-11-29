"""Summarise results_year/ (excluding days with TEMS data gaps)."""
import json, glob, sys, collections, datetime as dt
import numpy as np
BAD = {"20240212", "20241026", "20241027", "20241028"}   # TEMS data gaps (zero load / no PV)
def ok_fc(ds):
    d = dt.datetime.strptime(ds, "%Y%m%d").date()
    refs = {(d - dt.timedelta(days=7)).strftime("%Y%m%d"), (d - dt.timedelta(days=1)).strftime("%Y%m%d")}
    return not (refs & BAD)
def load(folder):
    R = collections.defaultdict(list)
    for f in glob.glob(f"{folder}/*.json"):
        r = json.load(open(f))
        if r["day"] not in BAD: R[r["alpha"]].append(r)
    return {k: sorted(v, key=lambda r: r["day"]) for k, v in R.items()}
def stats(rs):
    d1 = np.array([r["T2"]["maxf1"] - r["T2"]["f1_at_maxf4"] for r in rs])
    d4 = np.array([(r["T2"]["maxf4"] - r["T2"]["f4_at_maxf1"]) / 1e3 for r in rs])
    f1 = np.array([r["T1"]["maxf1"] for r in rs])
    e1 = np.array([r["T1"]["maxf1"] - r["T1"]["f1_at_maxf4"] for r in rs])
    e4 = np.array([(r["T1"]["maxf4"] - r["T1"]["f4_at_maxf1"]) / 1e3 for r in rs])
    t1 = sum(abs(r["T1"]["maxf1"] - r["T1"]["f1_at_maxf4"]) < 1e-3 for r in rs)
    fc = [r for r in rs if r.get("forecast_T2") and ok_fc(r["day"])]
    lf1 = np.array([r["T2"]["maxf1"] - r["forecast_T2"]["f1"]["f1"] for r in fc])
    lf4 = np.array([(r["T2"]["maxf4"] - r["forecast_T2"]["f4"]["f4"]) / 1e3 for r in fc])
    lm = np.array([r["forecast_err"]["load_mape"] for r in fc]); pv = np.array([r["forecast_err"]["pv_nmae"] for r in fc])
    return dict(n=len(rs), t1=t1, f1mean=f1.mean(), f1one=int((f1 > 0.999).sum()), nondeg=int((d1 > 0.005).sum()),
                d1med=np.median(d1), d1p90=np.percentile(d1, 90), d1max=d1.max(), d4med=np.median(d4), d4max=d4.max(),
                nfc=len(fc), lm=lm.mean(), pv=pv.mean(), lf1=lf1.mean(), lf1med=np.median(lf1), lf1p90=np.percentile(lf1, 90),
                lf4=lf4.mean(), lf4med=np.median(lf4), d1=d1, rs=rs,
                t1nondeg=int((e1 > 0.005).sum()), e1med=np.median(e1), e1p90=np.percentile(e1, 90), e1max=e1.max(),
                e4med=np.median(e4), e1=e1)
if __name__ == "__main__":
    R = load(sys.argv[1])
    for al in sorted(R):
        s = stats(R[al])
        print(al, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if k not in ("d1", "rs", "e1")})
