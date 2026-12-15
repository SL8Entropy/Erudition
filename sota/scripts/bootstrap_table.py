"""Well-level bootstrap 95% intervals for every method whose holdout predictions exist on disk.

Pooled RMSE = sqrt(sum SSE_w / sum n_w), so resampling the 155 wells with replacement (the same draw for every
method, i.e. paired) gives an interval for each method and for each method's gap to our student, seed by seed.
Reads only. Metric caveat: the 1st-place .pqt files hold the holdout-picked checkpoint ("reported", optimistic
by 0.06-0.19 ft), AnchorCNN files hold model_last with 8-phase TTA; there is no per-row file for the late average.

    python sota/scripts/bootstrap_table.py            (from the worktree root)
    python sota/scripts/bootstrap_table.py --selftest
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WT = Path(__file__).resolve().parents[2]
MAIN = WT.parents[2]                       # .claude/worktrees/<name> -> repo root
ABL = MAIN / "ablation_study/pipeline/results"
B, SEED = 5000, 0


def sse_from_pqt(p, col="TVT_pred"):
    d = pd.read_parquet(p, columns=["well_id", "TVT", col])
    e2 = (d[col] - d["TVT"]) ** 2
    g = e2.groupby(d["well_id"])
    return g.sum(), g.size()


def boot(sse: pd.DataFrame, n: pd.Series, ref: str):
    """sse: wells x methods; returns {method: (point, lo, hi, gap_lo, gap_hi, gap_point)} with gap = method - ref."""
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(n), (B, len(n)))
    N = n.to_numpy()[idx].sum(1)
    out = {}
    r_ref = np.sqrt(sse[ref].to_numpy()[idx].sum(1) / N)
    for m in sse:
        r = np.sqrt(sse[m].to_numpy()[idx].sum(1) / N)
        pt = float(np.sqrt(sse[m].sum() / n.sum()))
        g = r - r_ref
        out[m] = dict(pooled=pt, ci95=[float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))],
                      gap_vs_student=pt - float(np.sqrt(sse[ref].sum() / n.sum())),
                      gap_ci95=[float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))],
                      p_student_better=float(np.mean(g > 0)))
    return out


def selftest():
    w = pd.Index([f"w{i}" for i in range(50)])
    n = pd.Series(100, index=w)
    rng = np.random.default_rng(1)
    a = pd.Series(rng.uniform(80, 120, 50), index=w)       # ~1 ft RMSE
    s = pd.DataFrame({"ref": a, "worse": a * 4})            # 2x RMSE
    o = boot(s, n, "ref")
    assert abs(o["worse"]["pooled"] - 2 * o["ref"]["pooled"]) < 1e-9
    assert o["worse"]["gap_ci95"][0] > 0 and o["worse"]["p_student_better"] == 1.0
    assert o["ref"]["gap_ci95"] == [0.0, 0.0]
    print("selftest ok")


def main():
    res = {}
    cl = pd.read_csv(WT / "sota/results/classical_baselines_per_well.csv").set_index("well_id")
    for s in (1, 2):
        cols, n = {}, None
        for name, run in [("student", f"cnx_fastvit_kd_xslope_s{s}_ep150"), ("0801_V2", f"small_s{s}_ep150"),
                          ("x_slope teacher", f"x_slope_s{s}_ep150")]:
            cols[name], n = sse_from_pqt(ABL / run / "holdout_predictions.pqt")
        cols["geo prior"], _ = sse_from_pqt(ABL / f"small_s{s}_ep150/holdout_predictions.pqt", "geo_prior_TVT")
        # the half-budget C_s{s} runs kept only train.log / metrics, no prediction file
        cols["AnchorCNN full budget"], _ = sse_from_pqt(WT / f"kaggle2ndplace/runs/C_s{s}_e2300/holdout_predictions.pqt")
        for m in ("const", "dip", "dp"):                    # per-well RMSE back to SSE
            cols[f"classical {m}"] = cl[m].reindex(n.index) ** 2 * n
        sse = pd.DataFrame(cols)
        assert sse.notna().all().all() and len(sse) == 155 and n.sum() == 754_122
        res[f"seed{s}"] = boot(sse, n, "student")
        print(f"\nseed {s}  (B={B}, gap = method - student)")
        for m, v in sorted(res[f"seed{s}"].items(), key=lambda kv: kv[1]["pooled"]):
            print(f"  {m:24s} {v['pooled']:7.3f} [{v['ci95'][0]:6.3f}, {v['ci95'][1]:6.3f}]   "
                  f"gap {v['gap_vs_student']:+7.3f} [{v['gap_ci95'][0]:+6.3f}, {v['gap_ci95'][1]:+6.3f}]  "
                  f"P(student better) {v['p_student_better']:.2f}")
    (WT / "sota/results/bootstrap_table.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
