"""data_io.py — loaders for TEMS demand / PV and JEPX day-ahead prices."""
import csv, zipfile, os
import numpy as np

DAYS = [("Winter", "20240110", "WD"), ("Winter", "20240120", "WE"),
        ("Spring", "20240410", "WD"), ("Spring", "20240420", "WE"),
        ("Summer", "20240710", "WD"), ("Summer", "20240720", "WE"),
        ("Autumn", "20241010", "WD"), ("Autumn", "20241020", "WE")]
CDIR = ("Central Area Extra-High-Voltage Substation "
        "(for the North, Central, and South Areas)")
SOLAR = [("es001", [170, 182]), ("es139", [124]), ("es060", [233])]


def load_jepx(path, area="Tokyo Yen/kWh"):
    """JEPX day-ahead CSV → {YYYYMMDD: (24,) hourly mean of 48 half-hour slots}."""
    by_day = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = r["Date"].replace("-", "")
            by_day.setdefault(d, []).append((int(r["PeriodID"]), float(r[area])))
    out = {}
    for d, v in by_day.items():
        v.sort(); p = np.array([x for _, x in v])
        assert len(p) == 48, f"{d}: {len(p)} slots"
        out[d] = p.reshape(24, 2).mean(1)
    return out


def load_demand(root, ds):
    """5-min Central Area demand → (24,) hourly mean kW.
    Same as original loader: 287 readings (00:05–23:55), last one repeated."""
    p = os.path.join(root, CDIR, f"{ds}.csv")
    if os.path.exists(p):
        raw = open(p, encoding="utf-8").read()
    else:                                     # allow the original zip
        raw = zipfile.ZipFile(root).read(f"{CDIR}/{ds}.csv").decode("utf-8")
    v = [int(l.split(",")[1]) for l in raw.strip().split("\n") if l.strip()]
    while len(v) < 288: v.append(v[-1])
    return np.array([np.mean(v[i*12:(i+1)*12]) for i in range(24)])


# PV source rows, selected by POINT ID (first CSV column), not line number.
# The original loader used line numbers [es001: 170, 182; es139: 124;
# es060: 233] inside try/except: pass. With the TEMS files es001 has only
# 145 lines (IndexError → whole building silently skipped) and es139 line 124
# is a voltage row (rejected by the 'kW' filter). Only es060 line 233 was
# ever used — that is the PV in every published result (Apr 10 = 182.5 kWh).
PV_SOURCES_PAPER = [("es060", "233")]                 # Central Library, ≈30 kW
PV_SOURCES_ALL_CENTRAL = [("es060", "233"),           # Central Library (DkW)
                          ("es001", "173"),           # 40 kW array (DkW)
                          ("es001", "185")]           # 50 kW array (DkW)
# DkW (demand-average kW) is used for all three arrays so the measurement
# type matches the es060 row used in the original paper; its daily sums agree
# with the cumulative kWh meters to within ~1-6 %.
# DECIDED 25 Nov: revised paper uses ALL_CENTRAL (≈130 kW as described).


def load_pv(root, ds, alpha, sources=PV_SOURCES_ALL_CENTRAL):
    """Hourly PV [kW] × alpha. root: folder containing es001/, es060/ …
    (or hourly_<es>/<es>/). ds: 'YYYYMMDD'. Raises if a row is missing."""
    tot = np.zeros(24)
    for es, pid in sources:
        cands = [os.path.join(root, es, f"{ds[2:]}.csv"),
                 os.path.join(root, f"hourly_{es}", es, f"{ds[2:]}.csv")]
        path = next((p for p in cands if os.path.exists(p)), None)
        if path is None:
            raise FileNotFoundError(f"{es} {ds}: none of {cands}")
        rows = [l.split(",") for l in
                open(path, encoding="shift-jis").read().strip().split("\n")[1:]]
        row = [r for r in rows if r[0].strip() == pid]
        if len(row) != 1 or row[0][4].strip() != "kW" or "太陽光" not in row[0][3]:
            raise ValueError(f"{es} {ds}: point {pid} is not a single PV kW row")
        v = [float(x) if x.strip() not in ("", "-") else 0.0 for x in row[0][5:29]]
        tot += np.clip(v[:24], 0.0, None)
    return tot * alpha
