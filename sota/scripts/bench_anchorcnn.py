"""AnchorCNN speed per holdout well, comparable to ablation_study/pipeline/bench_speed.py.

bench_speed.py times the 1st-place U-Net forward for one well at batch 1 (input building excluded). Here, for each of
the 155 holdout wells at batch 1: the network forward + its DP decode (`predict_level`, which is the model's output
step, as the U-Net's soft-argmax is), in fp32 and in the run's own bf16 autocast, plus the CPU input building
separately. Wells vary in length, so the median over wells is reported, per round, over alternating rounds.

Run from kaggle2ndplace/ with an idle GPU:
    python ../sota/scripts/bench_anchorcnn.py runs/C_s1_e2300 --data <solution/data/train>
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
import anchor_train as at  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--data", required=True)
    p.add_argument("--rounds", type=int, default=3)
    a = p.parse_args()
    saved = json.loads((Path(a.run) / "args.json").read_text())
    args = at.parse_args(["--out", "_unused", "--data", a.data])
    for k, v in saved.items():
        if hasattr(args, k) and k not in ("out", "data"):
            setattr(args, k, v)
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = False  # every well has its own width: a per-shape search would dominate
    at.set_grid(row=args.row, gr_prefilter_ft=args.gr_prefilter_ft, pf_profiles=args.pf_channels,
                sib_sigma=args.sibling_sigma)
    names = at.well_names(a.data)
    _, ho = at.split_wells(names, args.train_frac)
    wells = at.load_wells(Path(a.data), names, Path(args.cache), log=lambda *_: None)
    model = at.build_model(args, dev, log=lambda *_: None)
    model.load_state_dict(torch.load(Path(a.run) / "model_last.pt", map_location=dev))
    model.eval()
    print("model loaded; building inputs", flush=True)
    n_par = sum(t.numel() for t in model.parameters()) / 1e6

    build_ms, xs = [], []
    for nm in ho:
        t0 = time.perf_counter()
        o = at.build_item(wells[nm], args.ps_col, with_label=False, md_phase=0.0)
        x = at.model_inputs([o["item"]], dev, model)
        torch.cuda.synchronize()
        build_ms.append((time.perf_counter() - t0) * 1e3)
        xs.append(x)
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    res = {"fp32": [], "bf16": []}
    with torch.no_grad():
        print("inputs built; timing", flush=True)
        for x in xs[:10]:                                   # warm-up, incl. cuDNN algorithm search
            model.predict_level(x)
        for _ in range(a.rounds):
            for mode in res:
                t = []
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mode == "bf16"):
                    for x in xs:
                        s.record(); model.predict_level(x); e.record()
                        torch.cuda.synchronize()
                        t.append(s.elapsed_time(e))
                res[mode].append(statistics.median(t))
                print(f"  round done: {mode} {res[mode][-1]:.1f} ms", flush=True)
    w = [x.shape[-1] for x in xs]
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | {a.run} | {n_par:.1f}M params | "
          f"batch 1 | {len(ho)} holdout wells, input width {min(w)}-{max(w)} cols (median {int(np.median(w))})")
    for mode, v in res.items():
        print(f"  net+DP {mode}: median over wells {statistics.median(v):.2f} ms  (per round: "
              + " ".join(f"{r:.1f}" for r in v) + ")")
    print(f"  CPU input build: median {statistics.median(build_ms):.1f} ms per well, "
          f"total {sum(build_ms) / 1e3:.1f} s for {len(ho)} wells (one phase; TTA8 builds 8)")


if __name__ == "__main__":
    main()
