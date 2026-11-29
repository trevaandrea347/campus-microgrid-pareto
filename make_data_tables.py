"""Regenerate Table 'scenarios' and Table 'tems_stats' from the raw data."""
import numpy as np
from data_io import *
import sys, os
# usage: python make_data_tables.py DATA_DIR spot_2024.csv
HR, JP = sys.argv[1], sys.argv[2]
DEM = os.path.join(HR, 'demand')
J = load_jepx(JP)
lab = {"20240110": "10 Jan", "20240120": "20 Jan", "20240410": "10 Apr", "20240420": "20 Apr",
       "20240710": "10 Jul", "20240720": "20 Jul", "20241010": "10 Oct", "20241020": "20 Oct"}
f = lambda x, n=0: f"{x:,.{n}f}".replace(",", "{,}")
print("% ---- tab:scenarios ----")
for s, d, k in DAYS:
    L = load_demand(DEM, d); pv = load_pv(HR, d, 1000) / 1000; p = J[d]
    print(f"{s} & {lab[d]} ({k}) & {f(L.mean())} & {pv.max():.1f} & {p.min():.2f}--{p.max():.2f} & {int((p < 8.5).sum())} \\\\")
print("% ---- tab:tems_stats ----")
for s, d, k in DAYS:
    L = load_demand(DEM, d); pv = load_pv(HR, d, 1)
    print(f"{lab[d]} & {s} {k} & {f(L.mean())} & {f(L.max())} & {int(L.argmax()):02d}:00 & "
          f"{pv.mean():.2f} & {pv.max():.2f} & {pv.sum():.1f} \\\\")
