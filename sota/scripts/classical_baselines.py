"""Classical (no-learning) TVT baselines on the fixed 155-well holdout. CPU only, numpy + pandas.

Methods, all predicting the rows where TVT_input is NaN:
  const   last known TVT carried forward.
  flat    flat layers: structural level u = TVT + Z stays at its last known value, so TVT = u_last - Z.
          (Textbook straw man: on these laterals it is far worse than const, because the beds dip.)
  dip     TVT extrapolated along MD with the slope fitted on the last W ft of the known prefix, times a
          shrink factor (shrink 0 = const). Fitting the slope of u instead was tried and is far worse: the
          prefix holds the build section, whose u-slope does not continue into the lateral.
  dp      DTW-style typewell matching: Viterbi over offsets d from the dip line, emission = squared misfit
          between the lateral GR (linearly calibrated to the typewell on the prefix) and the typewell GR at
          TVT = dip line + d, transition cost lam * (step in ft)^2. The classic dynamic-depth-warping
          correlator, made non-monotonic because a lateral goes up and down the section.

Hyperparameters are tuned on training wells only (the first 618 by sorted id), then frozen and scored once
on the holdout. Metric: pooled RMSE over all 754,122 holdout rows (no checkpoints, so no late average).

Usage:  python classical_baselines.py --data <.../solution/data/train> --out <sota/results>
        python classical_baselines.py --selftest
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

NULLS = ["nan", "NaN", "NA", ""]


# ------------------------------------------------------------------ data

def well_names(d: Path) -> list[str]:
    return sorted({p.name.split("__")[0] for p in d.glob("*__horizontal_well.csv")})


def split(names):  # same rule as seq_NN_holdout_eval.py / anchor_data.split_wells
    n = int(np.floor(len(names) * 0.8))
    return names[:n], names[n:]


def load(d: Path, name: str) -> dict:
    hw = pd.read_csv(d / f"{name}__horizontal_well.csv", na_values=NULLS,
                     usecols=["MD", "Z", "TVT", "GR", "TVT_input"]).sort_values("MD", kind="stable")
    tw = pd.read_csv(d / f"{name}__typewell.csv", na_values=NULLS)
    g = lambda df, c: pd.to_numeric(df[c], errors="coerce").to_numpy(np.float64)  # noqa: E731
    tt, tg = g(tw, "TVT"), g(tw, "GR")
    m = np.isfinite(tt) & np.isfinite(tg)
    o = np.argsort(tt[m], kind="stable")
    return dict(md=g(hw, "MD"), z=g(hw, "Z"), tvt=g(hw, "TVT"), gr=g(hw, "GR"),
                tin=g(hw, "TVT_input"), tw_t=tt[m][o], tw_g=tg[m][o])


def smooth(x: np.ndarray, k: int) -> np.ndarray:
    """NaN-aware centred moving average over k rows."""
    if k <= 1:
        return x
    v = np.isfinite(x)
    ker = np.ones(k)
    num = np.convolve(np.where(v, x, 0.0), ker, "same")
    den = np.convolve(v.astype(float), ker, "same")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


# ------------------------------------------------------------------ predictors

def dip_line(w: dict, window_ft: float, shrink: float):
    """Line through the last known TVT; returns (tvt_last, slope per ft MD, md_last, eval mask)."""
    known = np.isfinite(w["tin"])
    ev = ~known
    md, u = w["md"][known], w["tin"][known]
    last = len(md) - 1
    sel = md >= md[last] - window_ft
    s = np.polyfit(md[sel], u[sel], 1)[0] if sel.sum() >= 10 else 0.0
    return u[last], shrink * s, md[last], ev


def predict_simple(w: dict, method: str, window_ft=500.0, shrink=1.0) -> np.ndarray:
    known = np.isfinite(w["tin"])
    ev = ~known
    if method == "const":
        return np.full(ev.sum(), w["tin"][known][-1])
    if method == "flat":
        u_last = (w["tin"] + w["z"])[known][-1]
        return u_last - w["z"][ev]
    t0, s, md0, ev = dip_line(w, window_ft, shrink)
    return t0 + s * (w["md"][ev] - md0)


def predict_dp(w: dict, window_ft=500.0, shrink=1.0, lam=5.0, half_ft=60.0, h=0.5,
               max_step=2, gr_smooth=9, miss_cost=4.0) -> np.ndarray:
    u0, s, md0, ev = dip_line(w, window_ft, shrink)
    md = w["md"][ev]
    base = u0 + s * (md - md0)                           # dip-line TVT per eval row
    tw_t, tw_g = w["tw_t"], w["tw_g"]
    tw_sd = np.nanstd(tw_g) or 1.0

    # calibrate lateral GR to typewell GR on the prefix (tools and vintages differ)
    gr = smooth(w["gr"], gr_smooth)
    known = ~ev
    ref = np.interp(w["tin"][known], tw_t, tw_g, left=np.nan, right=np.nan)
    ok = np.isfinite(ref) & np.isfinite(gr[known])
    a, b = (np.polyfit(gr[known][ok], ref[ok], 1) if ok.sum() > 50 else (1.0, 0.0))
    g = a * gr[ev] + b

    offs = np.arange(-half_ft, half_ft + h / 2, h)       # state grid, ft from the dip line
    S, T = len(offs), len(md)
    cost = np.zeros(S)
    cost[np.abs(offs) > 1e-9] = 1e9                      # start exactly on the last known level
    bp = np.zeros((T, S), np.int8)
    shifts = range(-max_step, max_step + 1)
    trans = {k: lam * (k * h) ** 2 for k in shifts}
    for t in range(T):
        best = np.full(S, np.inf)
        arg = np.zeros(S, np.int8)
        for k in shifts:                                  # arrive at state i from state i-k
            c = np.full(S, np.inf)
            if k >= 0:
                c[k:] = cost[:S - k] if k else cost
            else:
                c[:k] = cost[-k:]
            c = c + trans[k]
            m = c < best
            best[m], arg[m] = c[m], k
        tvt = base[t] + offs
        e = np.interp(tvt, tw_t, tw_g, left=np.nan, right=np.nan)
        em = ((g[t] - e) / tw_sd) ** 2 if np.isfinite(g[t]) else np.zeros(S)
        em = np.where(np.isfinite(em), em, miss_cost)
        cost = best + em
        cost -= cost.min()
        bp[t] = arg
    path = np.empty(T, int)
    i = int(np.argmin(cost))
    for t in range(T - 1, -1, -1):
        path[t] = i
        i -= int(bp[t, i])
    return base + offs[path]


# ------------------------------------------------------------------ scoring

def score(wells: dict, fn) -> tuple[float, dict]:
    se, n, per = 0.0, 0, {}
    for name, w in wells.items():
        ev = ~np.isfinite(w["tin"])
        e = fn(w) - w["tvt"][ev]
        se += float(np.sum(e ** 2)); n += e.size
        per[name] = float(np.sqrt(np.mean(e ** 2)))
    return float(np.sqrt(se / n)), per | {"_rows": n}


def selftest():
    rng = np.random.default_rng(0)
    tw_t = np.arange(0, 400, 0.5)
    tw_g = smooth(rng.normal(80, 25, tw_t.size), 9)
    n = 3000
    md = np.arange(n, dtype=float)
    z = -0.02 * md                                        # well slowly climbing
    tvt = 200 + 8 * np.sin(md / 400) + 0.01 * md          # true path wanders 8 ft off any line
    gr = np.interp(tvt, tw_t, tw_g) + rng.normal(0, 3, n)
    tin = np.where(md < 1000, tvt, np.nan)
    w = dict(md=md, z=z, tvt=tvt, gr=gr, tin=tin, tw_t=tw_t, tw_g=tw_g)
    ev = md >= 1000
    r = lambda p: float(np.sqrt(np.mean((p - tvt[ev]) ** 2)))  # noqa: E731
    r_dip, r_dp = r(predict_simple(w, "dip", 300, 1.0)), r(predict_dp(w, 300, 1.0, lam=2.0))
    print(f"selftest: dip {r_dip:.2f} ft, dp {r_dp:.2f} ft")
    assert r_dp < 2.0 and r_dp < r_dip / 2, "DP tracker failed to follow a clean synthetic path"
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--n-tune", type=int, default=120, help="training wells used for tuning")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    names = well_names(a.data)
    tr, ho = split(names)
    assert len(ho) == 155 and ho[0] == "d07aed8f", (len(ho), ho[0])
    rng = np.random.default_rng(0)
    tune_names = sorted(rng.choice(tr, a.n_tune, replace=False))
    t0 = time.time()
    tune = {n: load(a.data, n) for n in tune_names}
    hold = {n: load(a.data, n) for n in ho}
    print(f"loaded {len(tune)} tune + {len(hold)} holdout wells in {time.time() - t0:.0f}s", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    log = {"tuning": {}}

    # dip: window x shrink grid on training wells
    grid = [(W, k) for W in (100, 250, 500, 1000, 2000, 1e9) for k in (0.0, 0.25, 0.5, 0.75, 1.0)]
    res = {f"{W:g}_{k}": score(tune, lambda w, W=W, k=k: predict_simple(w, "dip", W, k))[0] for W, k in grid}
    log["tuning"]["dip"] = res
    W, k = grid[int(np.argmin(list(res.values())))]
    print(f"dip tuned: window {W:g} ft, shrink {k}  (train {min(res.values()):.3f})", flush=True)

    # dp: lam grid on training wells, dip line as its prior
    lres = {}
    for lam in (0.5, 2.0, 8.0, 32.0, 128.0):
        t1 = time.time()
        lres[lam] = score(tune, lambda w, lam=lam: predict_dp(w, W, k, lam=lam))[0]
        print(f"  dp lam {lam}: train {lres[lam]:.3f}  ({time.time() - t1:.0f}s)", flush=True)
    log["tuning"]["dp_lam"] = {str(x): v for x, v in lres.items()}
    lam = min(lres, key=lres.get)

    methods = {
        "const": lambda w: predict_simple(w, "const"),
        "flat": lambda w: predict_simple(w, "flat"),
        "dip": lambda w: predict_simple(w, "dip", W, k),
        "dp": lambda w: predict_dp(w, W, k, lam=lam),
    }
    log["params"] = {"dip_window_ft": W, "dip_shrink": k, "dp_lam": lam, "n_tune": a.n_tune}
    log["holdout"] = {}
    per_well = {}
    for m, fn in methods.items():
        pooled, per = score(hold, fn)
        rows = per.pop("_rows")
        v = np.array(list(per.values()))
        log["holdout"][m] = dict(pooled_rmse=pooled, rows=rows, well_p50=float(np.median(v)),
                                 well_p95=float(np.percentile(v, 95)))
        per_well[m] = per
        print(f"HOLDOUT {m:6s} pooled {pooled:.3f} ft  (rows {rows}, median well {np.median(v):.2f})", flush=True)
    (a.out / "classical_baselines.json").write_text(json.dumps(log, indent=2))
    pd.DataFrame({"well_id": list(hold)} | {m: [per_well[m][n] for n in hold] for m in methods}) \
        .to_csv(a.out / "classical_baselines_per_well.csv", index=False)


if __name__ == "__main__":
    main()
