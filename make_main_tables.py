r"""
make_main_tables.py — the compact tables used in the main text (Sections 6–10).
The full per-α tables (make_tables.py) go to the Supporting Information.

    python make_main_tables.py --data DATA --jepx spot_2024.csv --results results > main_tables.tex
"""
import argparse, os
import numpy as np
from data_io import DAYS, load_demand, load_pv, load_jepx
from make_tables import R, hv_ratio, baseline, num, pm, LAB, IDX

ALPHAS = [200, 500, 1000]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--jepx", required=True)
    ap.add_argument("--results", default="results")
    a = ap.parse_args(); J = load_jepx(a.jepx); res = R(a.results); P = print
    dem = os.path.join(a.data, "demand")
    lp = lambda d, al, t, o: res.get("lp_single", d, al, t)[0][o][o]
    ps = lambda d, al, t, o: [r["F"][IDX[o]] for r in res.get("pso", d, al, t, o)]
    front = lambda d, al, t, p: np.array(res.get("lp_front", d, al, t, p)[0]["front"])

    # ---------------- Table: TEMS statistics (Sec 6) ----------------
    P("% ==== tab:tems_stats rows ====")
    for s, d, k in DAYS:
        L = load_demand(dem, d); pv = load_pv(a.data, d, 1)
        P(f"{LAB[d]} & {s} {k} & {num(L.mean())} & {num(L.max())} & {int(L.argmax()):02d}:00 & "
          f"{pv.mean():.2f} & {pv.max():.2f} & {pv.sum():.1f} \\\\")

    # ---------------- Table: f1 all alpha (Sec 7.1) ----------------
    P("\n% ==== tab:f1_all ====")
    for s, d, k in DAYS:
        row = [s, f"{LAB[d]} ({k})"]
        for al in ALPHAS:
            L = load_demand(dem, d); PV = load_pv(a.data, d, al)
            b = baseline(L, PV, 15.39)[0]; l = lp(d, al, "T1", "f1"); p = np.mean(ps(d, al, "T1", "f1"))
            row += [f"{b:.3f}", f"{l:.3f}", f"{100*p/l:.1f}"]
        P(" & ".join(row) + " \\\\")

    # ---------------- Table: f4 alpha=200 (Sec 7.2) ----------------
    P("\n% ==== tab:f4_a200 ====")
    for s, d, k in DAYS:
        L = load_demand(dem, d); PV = load_pv(a.data, d, 200); row = [s, f"{LAB[d]} ({k})"]
        for t in ["T1", "T2"]:
            lam = 15.39 if t == "T1" else J[d]
            l = lp(d, 200, t, "f4"); p = ps(d, 200, t, "f4")
            row += [num(baseline(L, PV, lam)[3] / 1e3, 0, True), num(l / 1e3, 0, True),
                    f"{100 - 100*abs(l - np.mean(p))/abs(l):.1f}"]
        P(" & ".join(row) + " \\\\")

    # ---------------- Table: f4 at alpha 500/1000 compact ----------------
    P("\n% ==== tab:f4_high_alpha (LP max f4, k yen) ====")
    for s, d, k in DAYS:
        row = [s, f"{LAB[d]} ({k})"]
        for al in [500, 1000]:
            for t in ["T1", "T2"]:
                row.append(num(lp(d, al, t, "f4") / 1e3, 0, True))
        P(" & ".join(row) + " \\\\")

    # ---------------- Table: trade-off width across alpha (Sec 8.3) ----------------
    for TT in ["T1", "T2"]:
      P(f"\n% ==== tab:tradeoff_alpha {TT} (exact f1-f4 front: f1 range / f4 range k yen) ====")
      for s, d, k in DAYS:
        row = [s, f"{LAB[d]} ({k})"]
        for al in ALPHAS:
            F = front(d, al, TT, "f1-f4")
            df1 = F[:, 0].max() - F[:, 0].min(); df4 = (F[:, 1].max() - F[:, 1].min()) / 1e3
            row += [f"{df1:.3f}" if df1 > 5e-4 else "0", f"{df4:,.0f}".replace(",", "{,}") if df4 >= 0.5 else "0"]
        P(" & ".join(row) + " \\\\")

    # ---------------- Table: MOPSO f1-f4 T2 alpha=200 (Sec 8.2) ----------------
    for TT in ["T1", "T2"]:
      P(f"\n% ==== tab:mopso_f1f4_{TT}_a200 ====")
      for s, d, k in DAYS:
        runs = res.get("mopso", d, 200, TT, "f1-f4"); F0 = front(d, 200, TT, "f1-f4")
        Fs = [np.array(r["F"]) for r in runs]
        fb1 = [F[r["fb"], 0] for F, r in zip(Fs, runs)]; fb4 = [F[r["fb"], 3] for F, r in zip(Fs, runs)]
        hv = [hv_ratio(F[:, [0, 3]], F0) for F in Fs]; hv = [h for h in hv if h is not None]
        P(f"{s} & {LAB[d]} ({k}) & {F0[:,0].min():.3f}--{F0[:,0].max():.3f} & "
          f"{num(F0[:,1].min()/1e3)}--{num(F0[:,1].max()/1e3)} & {pm(fb1, 3)} & {pm(fb4, 0, 1e3, True)} & "
          f"{pm([r['sp'] for r in runs], 3)} & {pm(hv, 2) if hv else '--'} \\\\")

    # ---------------- Table: f2/f3 single (Sec 9) ----------------
    P("\n% ==== tab:f2f3_single (MWh) alpha 200 | 1000 ====")
    for s, d, k in DAYS:
        row = [s, f"{LAB[d]} ({k})"]
        for al in [200, 1000]:
            L = load_demand(dem, d); PV = load_pv(a.data, d, al); b = baseline(L, PV, 15.39)
            l3 = lp(d, al, "T1", "f3"); p3 = np.mean(ps(d, al, "T1", "f3"))
            row += [f"{PV.sum()/1e3:.1f}", f"{lp(d, al, 'T1', 'f2')/1e3:.1f}", f"{b[2]/1e3:.1f}",
                    f"{l3/1e3:.1f}", f"{100*p3/l3:.1f}"]
        P(" & ".join(row) + " \\\\")

    # ---------------- Table: MOPSO f2-f3 (Sec 10) ----------------
    P("\n% ==== tab:mopso_f2f3 (alpha 200 | 1000): exact f2 range, exact f3 range, fuzzy f2, fuzzy f3, HV ====")
    for s, d, k in DAYS:
        row = [s, f"{LAB[d]} ({k})"]
        for al in [200, 1000]:
            runs = res.get("mopso", d, al, "T1", "f2-f3"); F0 = front(d, al, "T1", "f2-f3")
            Fs = [np.array(r["F"]) for r in runs]
            hv = [hv_ratio(F[:, [1, 2]], F0) for F in Fs]; hv = [h for h in hv if h is not None]
            fb2 = np.mean([F[r["fb"], 1] for F, r in zip(Fs, runs)]) / 1e3
            fb3 = np.mean([F[r["fb"], 2] for F, r in zip(Fs, runs)]) / 1e3
            row += [f"{F0[:,0].min()/1e3:.1f}--{F0[:,0].max()/1e3:.1f}", f"{F0[:,1].min()/1e3:.1f}--{F0[:,1].max()/1e3:.1f}",
                    f"{fb2:.1f} / {fb3:.1f}", pm(hv, 2) if hv else "--"]
        P(" & ".join(row) + " \\\\")


if __name__ == "__main__":
    main()
