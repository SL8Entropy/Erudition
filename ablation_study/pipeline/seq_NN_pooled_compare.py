#!/usr/bin/env python3
"""Pooled multi-seed version of seq_NN_robust_compare.py.

Each well's squared errors are summed over all seeds, so a well is one unit:
k* removes a well from every seed at once, and the bootstrap resamples wells
with all their seeds together (seeds share the same 155 holdout wells, so they
are not independent samples). Same bar as one seed: k* >= 10, bootstrap >= 90%.

    python seq_NN_pooled_compare.py --base cnx_fastvit --treat cnx_fastvit_kd_xslope --seeds 1 2 3
"""
import argparse
from pathlib import Path

import pandas as pd

from seq_NN_robust_compare import bootstrap_delta, first_k_without_gain, load_predictions, per_well_sse, pooled_rmse, removal_curve

MIN_K, MIN_BOOT = 10, 0.90


def pooled_well_sse(recipe, seeds, results):
    frames = [per_well_sse(load_predictions(Path(results) / f"{recipe}_s{s}_ep150" / "holdout_predictions.pqt", "TVT_pred"))
              for s in seeds]
    for f in frames[1:]:
        if not f.index.equals(frames[0].index) or not (f["rows"] == frames[0]["rows"]).all():
            raise ValueError(f"{recipe}: seeds were not scored on the same wells and rows")
    return sum(frames)


def compare(base_name, treat_name, seeds, results, draws=2000, boot_seed=20260905):
    base, treat = pooled_well_sse(base_name, seeds, results), pooled_well_sse(treat_name, seeds, results)
    if not base.index.equals(treat.index) or not (base["rows"] == treat["rows"]).all():
        raise ValueError("base and treat were not scored on the same rows")
    rows = base["rows"].to_numpy(float)
    delta = pooled_rmse(treat["sse"].to_numpy(float), rows) - pooled_rmse(base["sse"].to_numpy(float), rows)
    curve = removal_curve(base, treat, len(base) - 1)
    k_star = first_k_without_gain(curve)
    boot = bootstrap_delta(base, treat, draws, boot_seed)
    better = int((treat["sse"] < base["sse"]).sum())
    passes = delta < 0 and (k_star or 0) >= MIN_K and boot["share_improving"] >= MIN_BOOT
    return dict(delta=delta, k_star=k_star, boot=boot, better=better, wells=len(base), passes=passes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--treat", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    r = compare(a.base, a.treat, a.seeds, a.results)
    b = r["boot"]
    print(f"{a.treat} vs {a.base}, seeds {a.seeds} pooled per well")
    print(f"pooled RMSE delta (picked checkpoints): {r['delta']:+.4f} ft; wells better {r['better']}/{r['wells']}")
    print(f"k* = {r['k_star']}  (bar >= {MIN_K})")
    print(f"bootstrap: p50={b['p50']:+.4f} [p05={b['p05']:+.4f}, p95={b['p95']:+.4f}], improving in {100 * b['share_improving']:.1f}% (bar >= {100 * MIN_BOOT:.0f}%)")
    print("RULE:", "passes" if r["passes"] else "fails")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
