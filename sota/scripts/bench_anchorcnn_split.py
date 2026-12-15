"""AnchorCNN time split: network forward vs its DP decode, 60 holdout wells, batch 1, fp32.
Run from kaggle2ndplace/:  python ../sota/scripts/bench_anchorcnn_split.py <solution/data/train>
"""
import json, statistics, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path.cwd()))
import anchor_train as at
from gr2tvt_model import dp_expected_level
D = sys.argv[1]
saved = json.loads(Path("runs/C_s1_e2300/args.json").read_text())
args = at.parse_args(["--out", "_u", "--data", D])
for k, v in saved.items():
    if hasattr(args, k) and k not in ("out", "data"): setattr(args, k, v)
dev = torch.device("cuda")
at.set_grid(row=args.row, gr_prefilter_ft=args.gr_prefilter_ft, pf_profiles=args.pf_channels, sib_sigma=args.sibling_sigma)
names = at.well_names(D); _, ho = at.split_wells(names, args.train_frac)
wells = at.load_wells(Path(D), names, Path(args.cache), log=lambda *_: None)
m = at.build_model(args, dev, log=lambda *_: None); m.load_state_dict(torch.load("runs/C_s1_e2300/model_last.pt", map_location=dev)); m.eval()
xs = [at.model_inputs([at.build_item(wells[n], args.ps_col, with_label=False, md_phase=0.0)["item"]], dev, m) for n in ho[:60]]
s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
def t(f):
    r = []
    for x in xs:
        s.record(); f(x); e.record(); torch.cuda.synchronize(); r.append(s.elapsed_time(e))
    return statistics.median(r)
with torch.no_grad():
    for x in xs[:5]: m.predict_level(x)
    outs = [m(x) for x in xs]
    for rnd in range(3):
        net = t(lambda x: m(x))
        it = iter(outs)
        dp = t(lambda x: (lambda o: dp_expected_level(o[0].float(), o[1].float(), m.win, start_col=m.ps_col))(next(it)))
        print(f"round {rnd}: network {net:.1f} ms, DP decode {dp:.1f} ms (median over 60 wells, fp32)", flush=True)
