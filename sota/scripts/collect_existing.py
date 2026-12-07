"""Collect every already-measured number on the 155-well holdout, with the file it came from.

Reads only; writes sota/results/existing_numbers.json. Run from the worktree root:
    python sota/scripts/collect_existing.py
Late averages for the 1st-place runs are recomputed by kaggle_1st_place/solution/seq_NN_honest_curve.py
(see SOTA_ANALYSIS.md); this script handles the files that script cannot read.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
out = {}


def jget(p, key):
    return json.loads((ROOT / p).read_text())[key]


# geo prior (non-ML, computed inside every 1st-place holdout run)
p = "kaggle_1st_place/solution/results/0801_V2_ep150/holdout_metrics.json"
out["geo_prior"] = dict(value=jget(p, "pooled_rmse_geo_prior_baseline"), metric="pooled RMSE, no training", source=p)

# 2nd-place particle filter, its improvement stages (training-free; one invocation each)
for run in ["X_pf", "X_pf_fixed", "X_pf_cal", "X_pf_final", "X_sibfull_w0_r1", "X_sibfull_w0_r2",
            "X_sibfull_w075_r1", "X_sibfull_w075_r2"]:
    p = f"kaggle2ndplace/runs/{run}/pf_metrics.json"
    out[f"pf_{run}"] = dict(value=jget(p, "pooled_rmse"), metric="pooled RMSE, no training", source=p)

# AnchorCNN (2nd-place formulation, C geometry), 120 epochs: --epoch-len 1150 (seeds 1-3) and the
# author's full budget --epoch-len 2300 (seeds 1-2, run for this comparison)
ev = re.compile(r"epoch\s+(\d+)/(\d+).*holdout pooled RMSE ([\d.]+) ft")
for key, run in [(f"anchorcnn_s{s}", f"kaggle2ndplace/runs/C_s{s}") for s in (1, 2, 3)] +                 [(f"anchorcnn_e2300_s{s}", f"kaggle2ndplace/runs/C_s{s}_e2300") for s in (1, 2)]:
    pts = [(int(m[1]), int(m[2]), float(m[3])) for m in ev.finditer((ROOT / run / "train.log").read_text())]
    n_ep = pts[0][1]
    late = [r for e, _, r in pts if e >= 80 * n_ep // 120]  # last third, same share as 100-150 of 150
    assert late, run
    out[key] = dict(
        last_tta8=jget(f"{run}/holdout_metrics.json", "pooled_rmse"),
        last_1phase=jget(f"{run}/holdout_metrics.json", "pooled_rmse_1phase"),
        late_avg_1phase=sum(late) / len(late), late_epochs=[e for e, _, r in pts if e >= 80 * n_ep // 120],
        metric="last = model_last (no test-set picking); late_avg_1phase = mean of single-phase holdout evals, "
               "epochs 80-119 of 120", source=f"{run}/train.log, holdout_metrics.json")

(ROOT / "sota/results").mkdir(parents=True, exist_ok=True)
(ROOT / "sota/results/existing_numbers.json").write_text(json.dumps(out, indent=2))
for k, v in out.items():
    print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a not in ("source", "metric")})
