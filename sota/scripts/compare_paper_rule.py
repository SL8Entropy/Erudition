"""Student vs every method with stored per-well errors, by the paper's own rule (Section III-J): per-seed and pooled
k* and bootstrap win rate, 2,000 resamples, seed 20260905. Imports the ablation's functions; reads only.

    python sota/scripts/compare_paper_rule.py > sota/results/compare_paper_rule.txt      (from the worktree root)
"""
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
WT = Path(__file__).resolve().parents[2]
PIPE = WT.parents[2] / "ablation_study/pipeline"
sys.path.insert(0, str(PIPE))
from seq_NN_robust_compare import (bootstrap_delta, first_k_without_gain, load_predictions, per_well_sse,  # noqa: E402
                                   pooled_rmse, removal_curve)

R = PIPE / "results"


def sse(path, col="TVT_pred"):
    return per_well_sse(load_predictions(Path(path), col))


def test(base, treat):
    assert base.index.equals(treat.index) and (base["rows"] == treat["rows"]).all()
    n = base["rows"].to_numpy(float)
    b, t = (pooled_rmse(f["sse"].to_numpy(float), n) for f in (base, treat))
    k = first_k_without_gain(removal_curve(base, treat, len(base) - 1))
    w = bootstrap_delta(base, treat, 2000, 20260905)["share_improving"]
    return f"ref {b:7.4f}  student {t:.4f}  delta {t - b:+8.4f}  k* {k}  win {100 * w:5.1f}%  " \
           f"wells better {int((treat['sse'] < base['sse']).sum())}/155"


student = {s: sse(R / f"cnx_fastvit_kd_xslope_s{s}_ep150/holdout_predictions.pqt") for s in (1, 2, 3)}
refs = {
    "0801_V2": {s: sse(R / f"small_s{s}_ep150/holdout_predictions.pqt") for s in (1, 2, 3)},
    "teacher x_slope": {s: sse(R / f"x_slope_s{s}_ep150/holdout_predictions.pqt") for s in (1, 2, 3)},
    "AnchorCNN 2300": {s: sse(WT / f"kaggle2ndplace/runs/C_s{s}_e2300/holdout_predictions.pqt") for s in (1, 2)},
    "geo prior": {s: sse(R / f"small_s{s}_ep150/holdout_predictions.pqt", "geo_prior_TVT") for s in (1, 2, 3)},
}
cl = pd.read_csv(WT / "sota/results/classical_baselines_per_well.csv").set_index("well_id")
for m in ("const", "dp"):
    f = student[1].copy()
    f.index.name = None
    f["sse"] = cl[m].reindex(f.index).to_numpy() ** 2 * f["rows"]
    f.index.name = student[1].index.name
    refs[m] = {s: f for s in (1, 2, 3)}

for name, base in refs.items():
    print(name)
    for s in base:
        print(f"  seed {s}  {test(base[s], student[s])}")
    print(f"  pooled  {test(sum(base.values()), sum(student[s] for s in base))}")
