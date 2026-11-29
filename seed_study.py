"""
seed_study.py — statistical variability of PSO and MOPSO across 20 random
seeds at alpha = 200 (all eight days), stored separately from the main
5-seed results.

    python seed_study.py --data DATA --jepx spot_2024.csv --out results_seeds --seeds 20
"""
import argparse, os, time
from multiprocessing import Pool
import run_all as R
from data_io import DAYS

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--jepx", required=True)
    ap.add_argument("--out", default="results_seeds"); ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--alpha", type=int, default=200)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); al = a.alpha
    jobs = []
    for _, d, _ in DAYS:
        for s in range(a.seeds):
            for o, t in [("f1", "T1"), ("f4", "T1"), ("f4", "T2"), ("f3", "T1")]:
                jobs.append(("pso", d, al, t, o, s, f"{a.out}/pso_{o}_{d}_{al}_{t}_s{s}.json"))
            for t in ["T1", "T2"]:
                jobs.append(("mopso", d, al, t, ["f1", "f4"], s, f"{a.out}/mopso_f1-f4_{d}_{al}_{t}_s{s}.json"))
            jobs.append(("mopso", d, al, "T1", ["f2", "f3"], s, f"{a.out}/mopso_f2-f3_{d}_{al}_T1_s{s}.json"))
    jobs = [j for j in jobs if not os.path.exists(j[-1])]
    print(len(jobs), "jobs", flush=True); t0 = time.time()
    with Pool(a.workers, initializer=R.init, initargs=(a.data, a.jepx)) as p:
        for i, _ in enumerate(p.imap_unordered(R.run, jobs), 1):
            if i % 50 == 0: print(i, "/", len(jobs), f"{time.time()-t0:.0f}s", flush=True)
    print("done")
