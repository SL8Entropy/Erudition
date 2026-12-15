"""Additional paper experiments. Run from ablation_study/pipeline. Use trusted local checkpoints only."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path("results/paper_tests")
SRC = ROOT / "source"
EPOCHS = [1, *range(5, 151, 5)]


def prepare():
    # Isolated snapshot so the original architecture and training files are unchanged.
    files = {p.name: p.read_text(encoding="utf8") for p in Path("experiments/bilzard").glob("seq_NN_*.py")}
    def insert(file, anchor, addition):
        if files[file].count(anchor) != 1:
            raise ValueError("Source changed. Review " + file)
        files[file] = files[file].replace(anchor, anchor + "\n" + addition)
    insert("seq_NN_cfg.py", '              ("x_slope", lambda s: deepcopy(slope_cfg)),',
           '              ("paper_tiny", lambda s: _tiny_synth(slope_cfg)),')
    insert("seq_NN_train.py", "                val_rmse = score_prediction_df(val_df)", '''                if phase_name == "train":
                    dest = Path(cfg.output_dir) / "epoch_rows"
                    dest.mkdir(exist_ok=True)
                    columns = ["well_id", "submit_index", "Z", "TVT", "TVT_pred"]
                    val_df[columns].to_parquet(dest / f"{epoch:03d}.parquet", index=False)''')
    SRC.mkdir(parents=True, exist_ok=False)
    for name, code in files.items():
        (SRC / name).write_text(code, encoding="utf8")
    print("Snapshot ready:", SRC)


def check():
    sys.path.insert(0, str(SRC.resolve()))
    import seq_NN_cfg as config
    registry = dict(config.SEQ_TRAIN_CFGS)
    for seed in (1, 2, 3):
        base = registry[f"x_slope_s{seed}"]
        tiny = registry[f"paper_tiny_s{seed}"]
        kd = registry[f"cnx_fastvit_kd_xslope_s{seed}"]
        assert tiny.seed == base.seed == kd.seed == seed
        assert tiny.unet_loss_weights == base.unet_loss_weights
        assert tiny.unet_loss_weights["slope"] > 0 and kd.unet_loss_weights["slope"] == 0
        assert tiny.unet_static_channels == base.unet_static_channels
        assert "convnext_tiny" in tiny.model_cfg["unet_timm_model_name"]
        print(seed, tiny.model_cfg["unet_timm_model_name"], kd.distill_teacher_dirs)


def paired(seed):
    import numpy as np
    import pandas as pd
    from types import SimpleNamespace
    sys.path.insert(0, str(SRC.resolve()))
    import seq_NN_train as train
    paths = [ROOT / f"{tag}_s{seed}" for tag in ("tiny", "student")]
    for path in paths:
        cfg = pd.read_csv(path / "holdout_split.csv", dtype=str)
        if cfg.split.value_counts().to_dict() != {"train":618, "holdout":155}:
            raise ValueError("Unexpected split")
        if path == paths[0]:
            split = cfg
        else:
            pd.testing.assert_frame_equal(split, cfg)
        log = (path / "seq_nn.log").read_text(encoding="utf8")
        if "batch size: train=4, val=4, grad_accum_steps=4" not in log or "HOLDOUT POOLED RMSE:" not in log:
            raise ValueError("Incomplete or incompatible training log")
    smoothing = SimpleNamespace(pred_sg_smooth=True, pred_sg_smooth_window=577,
        pred_sg_smooth_polyorder=1, pred_sg_smooth_blend=0.7261960515627183)
    best = float("inf")
    curves = []
    for ep in EPOCHS:
        frames = [pd.read_parquet(p / "epoch_rows" / f"{ep:03d}.parquet").set_index(
            ["well_id", "submit_index"], verify_integrity=True).sort_index() for p in paths]
        t,s = frames
        if len(t) != 754122 or set(t.index.get_level_values(0)) != set(split.loc[split.split=="holdout","well_id"]):
            raise ValueError("Unexpected IDs or row count")
        pd.testing.assert_frame_equal(t[["TVT","Z"]], s[["TVT","Z"]], check_exact=True)
        y = t.TVT.to_numpy(dtype=float)
        a,b = [f.TVT_pred.to_numpy(dtype=float) for f in frames]
        avg = (a+b)/2
        scores = [np.sqrt(np.mean((v-y)**2)) for v in (a,b,avg)]
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite score")
        curves.append([ep, *scores])
        if scores[2] < best:
            best = scores[2]
            selected = ep
            chosen = t.assign(TVT_pred=avg).reset_index()
    smoothed = train.apply_pred_sg_smooth(chosen, smoothing)
    curve = pd.DataFrame(curves, columns=["epoch","tiny","student","ensemble"]).set_index("epoch")
    print("Seed",seed,"ensemble selected epoch",selected,"smoothed",train.score_prediction_df(smoothed))
    print("Raw last\n", curve.loc[150], "\nRaw late mean\n", curve.loc[100:].mean())
    out = ROOT / f"ensemble_s{seed}"
    out.mkdir(exist_ok=False)
    curve.to_csv(out / "errors.csv")
    smoothed.to_parquet(out / "selected.parquet", index=False)
    (out / "metrics.json").write_text(json.dumps(dict(selected_epoch=selected,
        selected_smoothed=float(train.score_prediction_df(smoothed)),
        last=curve.loc[150].to_dict(), late=curve.loc[100:].mean().to_dict()), indent=2))


def bench(args):
    import numpy as np
    import torch
    from fusion_eval import load, dummy_batch
    torch.set_num_threads(4)
    torch.manual_seed(7)
    dev = args.device
    if dev == "cuda":
        print(torch.cuda.get_device_name(0))
        torch.backends.cudnn.benchmark = True
    print("Torch",torch.__version__,"threads",torch.get_num_threads())
    runs = [load(folder) for folder in args.folders]
    cfg = runs[0][0]
    for c,_ in runs:
        if (c.seed, tuple(c.unet_static_channels), c.num_bins, c.typewell_len, c.target_stats["unet"]) != (
                cfg.seed, tuple(cfg.unet_static_channels), cfg.num_bins, cfg.typewell_len, cfg.target_stats["unet"]):
            raise ValueError("Use matched seed and feature definitions")
    models = [m.to(dev) for _,m in runs]
    print("Deployed parameters", sum(p.numel() for m in models for p in m.parameters()))
    x, aux, count, mask = dummy_batch(cfg, dev)
    def forward():
        outputs = [m(x, aux, bin_count=count, row_mask=mask) for m in models]
        return sum(outputs)/len(outputs) if len(outputs)>1 else outputs[0]
    def sync():
        if dev == "cuda":
            torch.cuda.synchronize()
    with torch.inference_mode():
        if args.profile:
            if dev != "cuda" or len(models)!=1 or not torch.cuda.is_bf16_supported():
                raise ValueError("Profile one model on a BF16 capable GPU")
            from torch.profiler import profile, ProfilerActivity
            for layout, fmt in [("NCHW",torch.contiguous_format),("NHWC",torch.channels_last)]:
                models[0].to(memory_format=fmt)
                x = x.contiguous(memory_format=fmt)
                for bf in (False,True):
                    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=bf):
                        for _ in range(20):
                            forward()
                        sync()
                        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
                            for _ in range(10):
                                forward()
                            sync()
                    print(layout,"BF16" if bf else "FP32")
                    print(prof.key_averages().table(sort_by="self_cuda_time_total",row_limit=25))
                    for event in prof.key_averages():
                        if event.key in ("aten::to","aten::_to_copy","aten::copy_"):
                            print(event.key,event.count,"self GPU us",getattr(event,"self_device_time_total",None))
            return
        medians = []
        for _ in range(5):
            for _ in range(20):
                forward()
            sync()
            times = []
            if dev=="cuda":
                start,end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            for _ in range(100):
                if dev=="cuda":
                    start.record()
                    forward()
                    end.record()
                    sync()
                    times.append(start.elapsed_time(end))
                else:
                    start = time.perf_counter()
                    forward()
                    times.append((time.perf_counter()-start)*1000)
            medians.append(np.percentile(times,[50,95]))
        print("FP32 batch 1, median of round medians and median of round p95, ms",np.median(medians,axis=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    sub.add_parser("check")
    sub.add_parser("paired").add_argument("seed", type=int, choices=[1,2,3])
    b = sub.add_parser("bench")
    b.add_argument("device",choices=["cpu","cuda"])
    b.add_argument("folders",type=Path,nargs="+")
    b.add_argument("--profile",action="store_true")
    a = parser.parse_args()
    if a.cmd=="prepare":
        prepare()
    elif a.cmd=="check":
        check()
    elif a.cmd=="paired":
        paired(a.seed)
    else:
        bench(a)
