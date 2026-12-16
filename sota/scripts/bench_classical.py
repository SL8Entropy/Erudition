"""CPU time of the no-train methods on the 155 holdout wells (file loading excluded), with the frozen tuned settings
from sota/results/classical_baselines.json. Single process, single thread of numpy work.

    python sota/scripts/bench_classical.py --data <solution/data/train> > sota/results/bench_classical.txt
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import classical_baselines as cb  # noqa: E402

WT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    a = p.parse_args()
    prm = json.loads((WT / "sota/results/classical_baselines.json").read_text())["params"]
    W, k, lam = prm["dip_window_ft"], prm["dip_shrink"], prm["dp_lam"]
    _, ho = cb.split(cb.well_names(a.data))
    wells = [cb.load(a.data, n) for n in ho]
    methods = {"const": lambda w: cb.predict_simple(w, "const"),
               "dip": lambda w: cb.predict_simple(w, "dip", W, k),
               "dp": lambda w: cb.predict_dp(w, W, k, lam=lam)}
    print(f"155 holdout wells, CPU, file loading excluded; dip W={W:g} shrink={k}, dp lam={lam:g}")
    for m, fn in methods.items():
        per = []
        for w in wells:
            t0 = time.perf_counter(); fn(w); per.append((time.perf_counter() - t0) * 1e3)
        print(f"  {m:6s} median {statistics.median(per):9.2f} ms/well   total {sum(per) / 1e3:7.2f} s")


if __name__ == "__main__":
    main()
