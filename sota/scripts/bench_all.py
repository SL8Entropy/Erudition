"""Cost of every deep model in the comparison, measured in one process so they share the GPU's conditions.

Per model: parameters, checkpoint size, GFLOPs per well (torch FlopCounterMode: convolutions and matmuls; elementwise
ops such as AnchorCNN's DP decode are not counted), latency per well at batch 1 (fp32 and bf16 autocast), throughput
at batch 8, peak GPU memory, and the time for the whole 155-well holdout. Rounds alternate between models so laptop
power-state drift hits all of them alike; each figure is the median over rounds.

Models: the 1st-place ConvNeXt-small U-Net (0801_V2 = `small`; the x_slope teacher has the same network), our
FastViT student (deployed, reparameterised) and AnchorCNN (EfficientNet-B0, C geometry). U-Nets get the fixed
16 x 345 x 400 input the pipeline builds for every well; AnchorCNN gets the real inputs of the holdout wells.
Reads only. From the worktree root, GPU otherwise idle:
    python sota/scripts/bench_all.py --data <solution/data/train> > sota/results/bench_all.txt
"""
import argparse
import json
import os
import pathlib
import pickle
import statistics
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True               # import from ablation_study without leaving __pycache__ there
import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

WT = Path(__file__).resolve().parents[2]
MAIN = WT.parents[2]
PIPE = MAIN / "ablation_study/pipeline"
K2 = WT / "kaggle2ndplace"
sys.modules.setdefault("pathlib._local", pathlib)     # cfg.pkl written by Python 3.13+
sys.path[:0] = [str(PIPE / "experiments/bilzard"), str(K2), str(K2 / "src")]
dev = torch.device("cuda")


def unet(run):
    d = PIPE / "results" / f"{run}_ep150"
    import seq_NN_cfg  # noqa: F401  (unpickling)
    cfg = pickle.loads((d / "cfg.pkl").read_bytes())
    payload = pickle.loads((d / "models.pkl").read_bytes())
    m = (payload[sorted(payload)[0]] if isinstance(payload, dict) else payload).eval().to(dev)
    bins, tw, ch = int(cfg.num_bins), int(cfg.typewell_len), len(cfg.unet_static_channels)

    def batch(b):
        return ((torch.randn(b, ch, bins, tw, device=dev), torch.randn(b, 2, tw, device=dev)),
                dict(bin_count=torch.full((b, bins), float(cfg.downsample), device=dev),
                     row_mask=torch.ones(b, bins, dtype=torch.bool, device=dev)))
    return m, d / "models.pkl", batch, (lambda a, k: m(*a, **k))


def anchor(run, data):
    import anchor_train as at
    saved = json.loads((K2 / run / "args.json").read_text())
    args = at.parse_args(["--out", "_unused", "--data", data])
    for k, v in saved.items():
        if hasattr(args, k) and k not in ("out", "data"):
            setattr(args, k, v)
    at.set_grid(row=args.row, gr_prefilter_ft=args.gr_prefilter_ft, pf_profiles=args.pf_channels,
                sib_sigma=args.sibling_sigma)
    names = at.well_names(data)
    _, ho = at.split_wells(names, args.train_frac)
    wells = at.load_wells(Path(data), names, Path(args.cache), log=lambda *_: None)
    m = at.build_model(args, dev, log=lambda *_: None)
    m.load_state_dict(torch.load(K2 / run / "model_last.pt", map_location=dev))
    m.eval()
    xs = [at.model_inputs([at.build_item(wells[n], args.ps_col, with_label=False, md_phase=0.0)["item"]], dev, m)
          for n in ho]
    assert len({x.shape for x in xs}) == 1, "batching below assumes one input width"
    it = [0]

    def batch(b):
        i = it[0]; it[0] = (i + b) % (len(xs) - b)
        return (torch.cat(xs[i:i + b]),), {}
    return m, K2 / run / "model_last.pt", batch, (lambda a, k: m.predict_level(*a)), (lambda a, k: m(*a))


def latency(fn, batch, b, iters, bf16):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        for _ in range(iters):
            a, k = batch(b)
            s.record(); fn(a, k); e.record()
            torch.cuda.synchronize()
            t.append(s.elapsed_time(e))
    return statistics.median(t)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--iters", type=int, default=50)
    a = p.parse_args()
    torch.backends.cudnn.benchmark = True     # every model here has one fixed input shape
    models = {}
    for name, run in [("1st-place U-Net (0801_V2 / x_slope teacher)", "small_s1"),
                      ("Student, FastViT-SA12 (ours)", "cnx_fastvit_kd_xslope_s1")]:
        m, f, batch, fn = unet(run)
        models[name] = dict(m=m, file=f, batch=batch, fns={"total": fn})
    m, f, batch, fn, net = anchor("runs/C_s1_e2300", a.data)
    models["AnchorCNN (2nd-place formulation)"] = dict(m=m, file=f, batch=batch, fns={"total": fn, "network only": net})

    info = {}
    for name, d in models.items():
        a1, k1 = d["batch"](1)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            list(d["fns"].values())[-1](a1, k1)       # the network forward (for U-Nets that is the whole model)
        for fn in d["fns"].values():                  # warm-up incl. cuDNN search, both precisions, both batches
            for bf in (False, True):
                for b in (1, 8):
                    latency(fn, d["batch"], b, 5, bf)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()          # every loaded model's weights + inputs: subtract them
        torch.cuda.reset_peak_memory_stats()
        latency(d["fns"]["total"], d["batch"], 1, 5, False)
        wmib = sum(t.numel() * t.element_size() for t in d["m"].parameters()) / 2**20
        info[name] = dict(params_m=sum(t.numel() for t in d["m"].parameters()) / 1e6,
                          file_mb=d["file"].stat().st_size / 2**20, gflops=fc.get_total_flops() / 1e9,
                          peak_mib=wmib + (torch.cuda.max_memory_allocated() - base) / 2**20)  # own weights + working memory
    rows = {(n, f, mode): [] for n, d in models.items() for f in d["fns"] for mode in ("fp32", "bf16", "b8")}
    for r in range(a.rounds):
        for n, d in models.items():
            for f, fn in d["fns"].items():
                rows[(n, f, "fp32")].append(latency(fn, d["batch"], 1, a.iters, False))
                rows[(n, f, "bf16")].append(latency(fn, d["batch"], 1, a.iters, True))
                rows[(n, f, "b8")].append(latency(fn, d["batch"], 8, a.iters // 4, False) / 8)
        print(f"round {r + 1}/{a.rounds} done", file=sys.stderr, flush=True)

    print(f"GPU {torch.cuda.get_device_name(0)} | torch {torch.__version__} | {a.rounds} interleaved rounds x "
          f"{a.iters} iters, median | {time.strftime('%Y-%m-%d %H:%M')}")
    print(f"{'model':46s} {'params':>7s} {'file MB':>8s} {'GFLOPs':>7s} {'peakMiB':>8s} {'part':>13s} "
          f"{'fp32 ms':>8s} {'bf16 ms':>8s} {'b8 ms/well':>10s} {'wells/s':>8s} {'155 wells s':>11s}")
    out = {}
    for n, d in models.items():
        i = info[n]
        for f in d["fns"]:
            v = {mode: statistics.median(rows[(n, f, mode)]) for mode in ("fp32", "bf16", "b8")}
            print(f"{n:46s} {i['params_m']:6.1f}M {i['file_mb']:8.1f} {i['gflops']:7.1f} {i['peak_mib']:8.0f} "
                  f"{f:>13s} {v['fp32']:8.2f} {v['bf16']:8.2f} {v['b8']:10.2f} {1000 / v['b8']:8.1f} "
                  f"{155 * v['fp32'] / 1000:11.2f}")
            out[f"{n} | {f}"] = i | {k + "_ms": x for k, x in v.items()} | {
                "per_round": {mode: rows[(n, f, mode)] for mode in ("fp32", "bf16", "b8")}}
    (WT / "sota/results/bench_all.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
