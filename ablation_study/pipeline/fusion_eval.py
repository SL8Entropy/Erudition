"""Evaluate trusted local training artifacts, never retrain or overwrite a run."""
import argparse
import json
import re
import pathlib
import pickle
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.modules.setdefault("pathlib._local", pathlib)
sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments" / "bilzard"))
import seq_NN_train as train
from bench_speed import dummy_batch


def load(folder):
    with (folder / "cfg.pkl").open("rb") as f:
        cfg = pickle.load(f)
    log = (folder / "seq_nn.log").read_text(encoding="utf8", errors="replace")
    match = re.search(r"batch size: train=(\d+), val=(\d+), grad_accum_steps=(\d+)", log)
    actual = (cfg.batch_size, cfg.val_batch_size, cfg.grad_accum_steps)
    if not match or tuple(map(int, match.groups())) != actual:
        raise ValueError(f"Check run provenance: cfg.pkl {actual} disagrees with or lacks matching seq_nn.log. Restore the same run's files together.")
    with (folder / "models.pkl").open("rb") as f:
        m = pickle.load(f)
    if isinstance(m, dict):
        m = m[sorted(m)[0]]
    return cfg, m.cpu().float().eval()


def cpu_bench(cfg, model, args):
    torch.set_num_threads(args.threads)
    x, aux, cnt, mask = dummy_batch(cfg, "cpu")
    timings = []
    for i in range(5 + args.iters):
        start = time.perf_counter()
        model(x, aux, bin_count=cnt, row_mask=mask)
        if i >= 5:
            timings.append(1000 * (time.perf_counter() - start))
    print("CPU FP32 network only, batch 1, threads", args.threads, "torch", torch.__version__,
          "median/p95 ms", np.percentile(timings, [50, 95]))
    if sys.platform == "win32":
        import ctypes
        counters = (ctypes.c_size_t * 12)()
        # PROCESS_MEMORY_COUNTERS begins with two DWORDs, then PeakWorkingSetSize.
        handle = ctypes.c_void_p(-1)
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), ctypes.sizeof(counters)):
            print("Process peak working set MiB including loading", counters[8 // ctypes.sizeof(ctypes.c_size_t)] / 2**20)


def stress(cfg, model, args):
    split = pd.read_csv(args.folder / "holdout_split.csv", dtype=str)
    support = split.loc[split.split == "train", "well_id"].tolist()
    wells = split.loc[split.split == "holdout", "well_id"].tolist()[:args.limit]
    if not wells or set(wells) & set(support):
        raise ValueError("Missing or overlapping validation split")
    cfg.train_path = Path("data/train").resolve()
    cfg.device, cfg.num_workers, cfg.persistent_workers = args.device, 0, False
    geo, _ = train.make_geo_prior_for_wells(cfg.train_path, cfg.train_path, support, wells,
        train.resolve_geo_prior_cfg(cfg), exclude_query_from_support=False)
    loader = train.make_loader(path=cfg.train_path, well_ids=wells, cfg=cfg, training=True,
        simulation=False, shuffle=False, batch_size=cfg.val_batch_size, seed=cfg.seed+2, geo_prior=geo,
        pf_cache_dir=None, pf_sample_cache_dir=None, drop_last=False)
    model = train.move_model_to_device(model, cfg)
    idx = list(cfg.unet_static_channels).index("geo_tvt_diff")
    scale = cfg.downsample * cfg.target_stats["d(TVT+Z)"][1]
    rows = []
    amp = cfg.amp_dtype != "float32" and args.device.startswith("cuda")
    print("AMP", cfg.amp_dtype if amp else "off", "batch", cfg.val_batch_size)
    if len(train.resolve_md_phases(cfg)) > 1:
        raise ValueError("Use a single-phase recipe")
    for batch in loader:
        x = batch["unet_static"].to(args.device)
        mask = batch["row_mask"].to(args.device)
        active = [torch.where(v)[0].to(args.device) for v in batch["suffix_mask"] & batch["row_mask"]]
        if any(a.numel() < 2 for a in active):
            raise ValueError("Need at least two suffix blocks")
        for drift in [0, -2, 2, -5, 5, -10, 10, "missing"]:
            xx = x.clone()
            for i, a in enumerate(active):
                if drift == "missing":
                    xx[i, idx] = 0
                else:
                    xx[i, idx, a[1:], :] += drift / ((a.numel()-1) * scale)
            with torch.amp.autocast(torch.device(args.device).type, dtype=getattr(torch, cfg.amp_dtype), enabled=amp):
                pred, extra = model(xx, batch["typewell_aux"].to(args.device),
                    bin_count=batch["bin_count"].to(args.device), row_mask=mask, extra_return=True)
            df = train.make_prediction_df(pred.float().cpu().numpy(), batch["meta"], cfg, True)
            w = extra.get("geo_weight")
            for i, (well, group) in enumerate(df.groupby("well_id", sort=False)):
                error = (group.TVT_pred - group.TVT).to_numpy(dtype=float)
                if not np.isfinite(error).all():
                    raise ValueError("Non-finite predictions or labels")
                rows.append(dict(well=well, drift=str(drift), n=len(error),
                    sse=error @ error, rmse=np.sqrt(np.mean(error**2)),
                    mean_gate=None if w is None else w[i,active[i]].mean().item()))
    out = pd.DataFrame(rows)
    if args.limit is None:
        clean = out[out.drift == "0"]
        raw = np.sqrt(clean.sse.sum() / clean.n.sum())
        metrics = json.loads((args.folder / "holdout_metrics.json").read_text(encoding="utf8"))
        expected = metrics["pooled_rmse_raw"]
        if clean.n.sum() != metrics["holdout_rows_scored"] or abs(raw - expected) > .02:
            raise ValueError(f"Clean replay {raw:.5f} vs archived {expected:.5f}. Check split, weights and runtime.")
    out.to_csv(args.out, index=False, mode="x")
    for key, group in out.groupby("drift", sort=False):
        print(key, "wells", len(group), "raw pooled RMSE ft", np.sqrt(group.sse.sum()/group.n.sum()),
              "well RMSE p90", group.rmse.quantile(.9))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--cpu-bench", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if not a.cpu_bench and (a.out is None or a.out.exists()):
        p.error("Specify an unused --out CSV path")
    with torch.inference_mode():
        (cpu_bench if a.cpu_bench else stress)(*load(a.folder), a)
