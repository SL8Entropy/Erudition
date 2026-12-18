"""Paired well bootstrap for one or more ordered seed pairs of fusion_eval CSVs."""
import argparse
import numpy as np
import pandas as pd

CONDITIONS = ["0", "-2", "2", "-5", "5", "-10", "10", "missing"]


def read(paths):
    frames = []
    for path in paths:
        df = pd.read_csv(path, dtype={"well": str, "drift": str})
        if set(df.drift) != set(CONDITIONS):
            raise ValueError(f"{path}: expected clean, six drifts and missing")
        frame = df.set_index(["well", "drift"], verify_integrity=True)
        index = pd.MultiIndex.from_product([sorted(df.well.unique()), CONDITIONS], names=["well","drift"])
        frame = frame.reindex(index)[["n", "sse"]]
        if not np.isfinite(frame.values).all() or (frame.n <= 0).any() or (frame.sse < 0).any():
            raise ValueError(f"{path}: incomplete or invalid results")
        if (frame.n.groupby(level=0).nunique() != 1).any():
            raise ValueError(f"{path}: row counts vary between conditions")
        frames.append(frame)
    return frames


def compare(base, treat, draws=2000, seed=20261215):
    if not base or len(base) != len(treat):
        raise ValueError("Provide equal numbers of baseline and treatment files in matched seed order")
    first = base[0]
    if any(not f.n.equals(first.n) for f in base + treat):
        raise ValueError("Well IDs or row counts differ")
    n = len(first) // len(CONDITIONS)
    if n < 2:
        raise ValueError("At least two wells required")
    data = np.stack([f.values for f in base + treat]).reshape(2, len(base), n, len(CONDITIONS), 2)
    rng = np.random.default_rng(seed)
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n)/n, size=draws)])
    sums = np.einsum("dw,aswck->dasck", weights, data, optimize=True)
    rmse = np.sqrt(sums[..., 1] / sums[..., 0]).mean(axis=2)
    scores = np.concatenate([rmse, rmse[:, :, 1:7].mean(axis=2, keepdims=True)], axis=2)
    delta = scores[:, 1] - scores[:, 0]
    low, high = np.percentile(delta[1:], [2.5, 97.5], axis=0)
    return pd.DataFrame(dict(condition=CONDITIONS+["mean_signed_drift_RMSE"], base=scores[0,0],
        treat=scores[0,1], delta=delta[0], lo95=low, hi95=high))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", nargs="+", required=True)
    p.add_argument("--treat", nargs="+", required=True)
    a = p.parse_args()
    print("Treatment minus baseline, ft. Negative favors treatment. Conditional on the supplied seeds.")
    print(compare(read(a.base), read(a.treat)).round(4).to_string(index=False))
