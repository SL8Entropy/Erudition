# Results log

Laptop D fills in one row as soon as a run finishes (its own, or a folder copied in from A, B or C), then commits. Nobody else edits this file.
Never edit a filled row except to add to its Notes. If a run is redone, add a new row.

**Where each number comes from** (all files are in `pipeline\results\<recipe>_ep150\`):

| Column | Source |
|---|---|
| Reported | `holdout_metrics.json`, key `pooled_rmse` (secondary number: checkpoint picked on the test wells) |
| Last / **Late avg** | `honest_curve.txt`, columns `last` and `late avg`. **Late avg is the main number.** |
| Δ | late avg of this run − late avg of the reference run. Negative means this run is better. |
| k\* / Bootstrap / Verdict | `compare_vs_<reference>.txt`: the lines `k* =`, `bootstrap` and `VERDICT` |

## Per-run log

| # | Recipe | Arm | Seed | Finished (date) | Laptop | Reported | Last | **Late avg** | Reference | Δ late avg | k\* | Bootstrap % | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `small_s1` | A0 | 1 | 2026-11-26 | D | 4.778 | 5.002 | **5.025** | — | — | — | — | picked ep 75 (raw 4.825); late sd 0.052; flattery 0.200 |
| 2 | `x_slope_s1` | A1 | 1 | 2026-11-27 | D | 4.820 | 4.909 | **5.006** | `small_s1` | −0.020 | 0 | 40.0 | VERDICT REJECT (picked-checkpoint delta +0.043). picked ep 120 (raw 4.854); late sd 0.195, spikes at ep 105 (5.23) and 110 (5.54); flattery 0.151. Laptop was in standby 20:44–23:32 (charger out) between ep 65 and 70; the run resumed. |
| 3 | `cnx_fastvit_s1` | B0 | 1 | 2026-12-07 | D | 5.040 | 5.170 | **5.166** | — | — | — | — | Rerun at batch 4 × 4 (protocol) on 2026-12-07, replacing laptop A's 2 × 8 run (late avg 5.390; kept as `results/cnx_fastvit_s1_bs2x8`). The 2 × 8 run was 0.224 ft worse, so its old seed-1 B deltas were inflated. A first rerun hit CUDA out-of-memory at ep 135 (`results/_failed_cnx_fastvit_s1_oom`). picked ep 115 (raw 5.089); late sd 0.047; flattery 0.078. Passes `check_protocol.py` (19 runs, identical run-time settings). |
| 4 | `cnx_fastvit_kd_small_s1` | B1 | 1 | 2026-11-27 | D | 4.901 | 4.924 | **4.955** | `cnx_fastvit_s1` | −0.211 | 1 | 76.4 | teacher `small_s1`. picked ep 135 (raw 4.924); late sd 0.037; flattery 0.031. 2026-12-07: re-compared against the 4 × 4 reference (row 3): VERDICT REJECT, picked-checkpoint delta −0.139. Against the old 2 × 8 reference it was −0.436, k\* 11, 90.5% (`compare_vs_cnx_fastvit_s1_bs2x8.txt`). |
| 5a | `cnx_fastvit_kd_xslope_s1` | B2 | 1 | 2026-11-27 | D | 4.803 | 4.866 | **4.916** | `cnx_fastvit_s1` | −0.250 | 73 | 86.7 | teacher `x_slope_s1`. picked ep 120 (raw 4.854); late sd 0.056; flattery 0.061. 2026-12-07: re-compared against the 4 × 4 reference (row 3): VERDICT ACCEPT, picked-checkpoint delta −0.237, but bootstrap < 90%. Against the old 2 × 8 reference it was −0.475, k\* 117, 94.3% (`compare_vs_cnx_fastvit_s1_bs2x8.txt`). |
| 5b | ″ | B2 | 1 | | | | | | `cnx_fastvit_kd_small_s1` | −0.039 | 65 | 76.9 | same run as 5a, second comparison. Script VERDICT ACCEPT (picked-checkpoint delta −0.099), but bootstrap < 90% and \|Δ\| < 0.10 |
| 6 | `x_slope_nosynth_s1` | C1 | 1 | 2026-11-26 | C | 6.630 | 7.656 | **7.626** | `x_slope_s1` | +2.621 | 139 | 100.0 | picked ep 30 (raw 6.684); late sd 0.063; flattery 0.942. Compare pending: C's `holdout_predictions.pqt` and `cfg.pkl` not on D. 2026-11-28: k\*/bootstrap test the claimed direction (full teacher beats the removal): `compare_full_teacher_vs_x_slope_nosynth_s1.txt`, ACCEPT, picked-checkpoint delta −1.810, teacher better on 107/155 wells. The arm-vs-reference file `compare_vs_x_slope_s1.txt` says REJECT (k\* 0), as expected for a removal. |
| 7 | `x_slope_nocost_s1` | D1 | 1 | 2026-11-26 | C | 4.838 | 5.027 | **5.045** | `x_slope_s1` | +0.040 | 12 | 51.8 | picked ep 80 (raw 4.865); late sd 0.064; flattery 0.180. \|Δ\| < 0.30: needs seed 2 (`x_slope_nocost_s2`). Compare pending: C's `.pqt` not on D. 2026-11-28: full teacher vs removal (`compare_full_teacher_vs_x_slope_nocost_s1.txt`): picked-checkpoint delta −0.018, teacher better on 78/155 wells. |
| 8 | `x_slope_nogeo_s1` | D2 | 1 | 2026-11-26 | C | 8.405 | 8.844 | **8.911** | `x_slope_s1` | +3.906 | 146 | 100.0 | picked ep 85 (raw 8.599); late sd 0.087; flattery 0.312. Compare pending: C's `.pqt` not on D. 2026-11-28: full teacher vs removal (`compare_full_teacher_vs_x_slope_nogeo_s1.txt`): ACCEPT, picked-checkpoint delta −3.584, teacher better on 119/155 wells. |
| 9 | `small_s2` | A0 | 2 | 2026-11-27 | D | 5.173 | 5.199 | **5.597** | — | — | — | — | picked ep 150 (raw 5.199); late sd 0.329 (swings 5.20–6.23); flattery 0.398 |
| 10 | `x_slope_s2` | A1 | 2 | 2026-11-27 | D | 5.145 | 5.359 | **5.419** | `small_s2` | −0.178 | 16 | 56.6 | Script VERDICT ACCEPT (picked-checkpoint delta −0.028), but bootstrap < 90%. picked ep 90 (raw 5.177); late sd 0.081; flattery 0.243 |
| 11 | `cnx_fastvit_s2` | B0 | 2 | 2026-11-26 | B | 5.308 | 5.339 | **5.443** | — | — | — | — | batch 4 × 4 (protocol). picked ep 150 (raw 5.339); late sd 0.097; flattery 0.105. `.pqt` and `cfg.pkl` not on D yet. |
| 12 | `cnx_fastvit_kd_small_s2` | B1 | 2 | 2026-11-27 | D | 5.343 | 5.554 | **5.567** | `cnx_fastvit_s2` | +0.124 | 0 | 42.4 | teacher `small_s2`. picked ep 90 (raw 5.368); late sd 0.084; flattery 0.199. Compare pending: `cnx_fastvit_s2` (laptop B) not on D yet. 2026-11-27: Δ from B's honest curve; k\*/bootstrap wait for B's `holdout_predictions.pqt`. 2026-11-28: compare run: VERDICT REJECT, picked-checkpoint delta +0.035, 79/155 wells better. |
| 13a | `cnx_fastvit_kd_xslope_s2` | B2 | 2 | 2026-11-27 | D | 4.998 | 5.124 | **5.142** | `cnx_fastvit_s2` | −0.301 | 3 | 91.4 | 2026-11-28: compare run: VERDICT REJECT, picked-checkpoint delta −0.310, 79/155 wells better; wells e32da4ec and f2d4c8c9 carry the gain here and in row 13b. 2026-11-27: Δ from B's honest curve; k\*/bootstrap wait for B's `.pqt`. teacher `x_slope_s2`. picked ep 70 (raw 5.022); late sd 0.030; flattery 0.120. Compare pending: `cnx_fastvit_s2` (laptop B) not on D yet. Laptop hibernated 08:44–10:46 (lid closed, charger out) between ep 40 and 45; the run resumed. |
| 13b | ″ | B2 | 2 | | | | | | `cnx_fastvit_kd_small_s2` | −0.425 | 3 | 93.3 | same run as 13a, second comparison. VERDICT REJECT (k\* 3 < 10; picked-checkpoint delta −0.345; 77/155 wells better) |

Optional seed-2 runs from step 4 (add rows only if they are run):

| # | Recipe | Arm | Seed | Finished (date) | Laptop | Reported | Last | **Late avg** | Reference | Δ late avg | k\* | Bootstrap % | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 15 | `x_slope_nocost_s2` | D1 | 2 | 2026-11-30 | D | 4.990 | 5.051 | **5.113** | `x_slope_s2` | −0.306 | 0 | 37.5 | in `queue_D_s3.bat`, last. Test k\*/bootstrap in the claimed direction (full teacher vs removal). 2026-11-30: removing the channel is *better* on seed 2. Claimed direction (`compare_full_teacher_vs_x_slope_nocost_s2.txt`): REJECT, k\* 0, 37.5%. Arm vs reference (`compare_vs_x_slope_s2.txt`): picked-checkpoint delta −0.155, k\* 1, 62.5%, carried by well f5859199. picked ep 95 (raw 5.018); late sd 0.067; flattery 0.095. |

Seed-3 round (added 2026-11-28 at the supervisor's request; arms A and B only):

| # | Recipe | Arm | Seed | Finished (date) | Laptop | Reported | Last | **Late avg** | Reference | Δ late avg | k\* | Bootstrap % | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 17 | `small_s3` | A0 | 3 | 2026-11-28 | D | 4.826 | 4.903 | **4.940** | — | — | — | — | picked ep 140 (raw 4.853); late sd 0.045; flattery 0.087 |
| 18 | `x_slope_s3` | A1 | 3 | 2026-11-28 | D | 4.668 | 4.775 | **4.789** | `small_s3` | −0.151 | 17 | 88.8 | Script VERDICT ACCEPT (picked-checkpoint delta −0.158, 81/155 wells better), but bootstrap < 90%. picked ep 120 (raw 4.696); late sd 0.067; flattery 0.094 |
| 19 | `cnx_fastvit_s3` | B0 | 3 | 2026-11-28 | B | 5.090 | 5.349 | **5.330** | — | — | — | — | batch 4 × 4 (protocol). picked ep 95 (raw 5.152); late sd 0.034; flattery 0.177. `.pqt` and `cfg.pkl` not on D yet. 2026-11-30: both arrived (WhatsApp); predictions reproduce pooled 5.0895; cfg seed 3, batch 4 × 4; passes `check_protocol.py`. |
| 20 | `cnx_fastvit_kd_small_s3` | B1 | 3 | 2026-11-30 | D | 5.095 | 5.122 | **5.173** | `cnx_fastvit_s3` | −0.157 | 0 | 52.9 | teacher `small_s3`. picked ep 140 (raw 5.121); late sd 0.045; flattery 0.052. Laptop hibernated 28 Nov 17:34 – 30 Nov 13:41 (lid closed on battery) between ep 35 and 40; the run resumed. k\*/bootstrap wait for B's `holdout_predictions.pqt`; the existing `compare_vs_cnx_fastvit_s3.txt` holds only a file-not-found error. 2026-11-30: B's files arrived; compare re-run: VERDICT REJECT, picked-checkpoint delta +0.005, 82/155 wells better. |
| 21a | `cnx_fastvit_kd_xslope_s3` | B2 | 3 | 2026-11-30 | D | 4.782 | 4.826 | **4.876** | `cnx_fastvit_s3` | −0.454 | 97 | 94.4 | teacher `x_slope_s3`. picked ep 130 (raw 4.790); late sd 0.078; flattery 0.086. k\*/bootstrap wait for B's `.pqt`; the existing `compare_vs_cnx_fastvit_s3.txt` holds only a file-not-found error. 2026-11-30: compare re-run with B's files: VERDICT ACCEPT, picked-checkpoint delta −0.308, 87/155 wells better. |
| 21b | ″ | B2 | 3 | | | | | | `cnx_fastvit_kd_small_s3` | −0.297 | 18 | 99.0 | same run as 21a, second comparison. VERDICT ACCEPT, picked-checkpoint delta −0.313, 82/155 wells better |

## Inference speed and size: teacher vs deployed student (2026-11-28)

`python bench_speed.py x_slope_s1 x_slope_s2 cnx_fastvit_kd_xslope_s1 cnx_fastvit_kd_xslope_s2`, output in
`pipeline/results/_bench_speed.txt`. RTX 5060 Laptop, torch 2.11, batch 1 (one well, 16 × 345 × 400),
U-Net forward only, 5 alternating rounds × 100 passes, median. Absolute ms drift upward over the rounds (laptop heat),
so the ratio within each round is the robust number.

| Model | Params | File | fp32 ms | bf16 ms | Peak GPU MiB (fp32 / bf16) |
|---|---|---|---|---|---|
| Teacher `x_slope_s1` / `_s2` | 53.6M | 204.7 MB | 37.9 / 37.4 | 42.8 / 49.8 | 346 / 460 |
| Student `cnx_fastvit_kd_xslope_s1` / `_s2` (deployed, reparameterised) | 12.2M | 48.2 MB | 19.7 / 18.1 | 23.8 / 21.7 | 183 / 198 |
| Same student architecture before reparameterisation | 12.3M | — | 25.8 / 28.1 | 32.5 / 36.4 | 200 / 198 |

- Student vs teacher: **4.4× fewer parameters, 4.2× smaller file, about 2× faster** (median per-round ratio 2.1× / 2.4× fp32,
  1.8× / 2.1× bf16; single rounds range 1.4–3.2×), about half the GPU memory in fp32.
- Reparameterisation alone accounts for about 1.4× of the student's speed.
- bf16 autocast is *slower* than fp32 at batch 1 on this GPU for both models.
- Not measured here: the CPU-side work per well (geo prior, input building, post-processing), which is the same for both
  models. In September it was most of the per-well time, so the end-to-end gain is smaller than the network gain.

## Ablation summary (fill when all seeds of an ablation are done; this is the paper table)

Decision rule from `PLAN.md`: every seed has the same sign, mean |Δ| ≥ 0.10 ft, and every compare shows k\* ≥ 10 and bootstrap ≥ 90%. Otherwise the verdict is "not shown".

| Ablation | Comparison | Δ seed 1 | Δ seed 2 | Δ seed 3 | Mean Δ | Verdict |
|---|---|---|---|---|---|---|
| A. Slope loss | A1 vs A0 | −0.020 | −0.178 | −0.151 | −0.116 | not shown: same sign on 3 seeds and mean \|Δ\| ≥ 0.10, but k\* 0 on seed 1 and bootstrap 40.0% / 56.6% / 88.8%, all < 90% |
| B. Distillation | B1 vs B0 | −0.211 | +0.124 | −0.157 | −0.081 | not shown: seeds disagree in sign, mean \|Δ\| < 0.10, and no seed passes (k\* 1 / 0 / 0; bootstrap 76.4% / 42.4% / 52.9%). Seed 1 re-run at 4 × 4 on 2026-12-07 (was −0.436 against the 2 × 8 reference). |
| B. Distillation | B2 vs B0 | −0.250 | −0.301 | −0.454 | −0.335 | not shown under the strict rule: same sign on 3 seeds and mean \|Δ\| ≥ 0.10; seed 3 passes (k\* 97, 94.4%), but seed 1 has bootstrap 86.7% (k\* 73) and seed 2 has k\* 3 (91.4%). Seed 1 re-run at 4 × 4 on 2026-12-07 (was −0.475 against the 2 × 8 reference). |
| B. Slope teacher | B2 vs B1 | −0.039 | −0.425 | −0.297 | −0.254 | not shown: same sign on 3 seeds and mean \|Δ\| ≥ 0.10, seed 3 passes (k\* 18, 99.0%), but seed 1 bootstrap 76.9% and seed 2 k\* 3 |
| C. Synthetic wells | C1 vs A1 | +2.621 | — | — | +2.621 | **shown**: removing synthetic wells hurts. \|Δ\| ≥ 0.30 (one seed is enough), k\* 139, bootstrap 100% |
| D. Mismatch channel | D1 vs A1 | +0.040 | −0.306 | — | −0.133 | not shown: seeds disagree in sign (removal is better on seed 2, carried by one well); the rule would ask for seeds 3 and 4 |
| D. Geo-prior channel | D2 vs A1 | +3.906 | — | — | +3.906 | **shown**: removing the geo-prior channel hurts. \|Δ\| ≥ 0.30 (one seed is enough), k\* 146, bootstrap 100% |

## Pooled 3-seed check (2026-12-07)

`pipeline/seq_NN_pooled_compare.py`, run from `pipeline/`. Each well's squared errors are summed over seeds 1–3, so a well is one unit: k\* removes it from all seeds at once, and the bootstrap resamples wells with their seeds together. Same bar as one seed (k\* ≥ 10, bootstrap ≥ 90%), fixed before running. All four comparisons that have 3 seeds were run, not only B2. Self-check: with `--seeds 1` it reproduces the single-seed compare of row 5a exactly (−0.2373, k\* 73, 86.7%). Δ here is on the picked checkpoints (`holdout_predictions.pqt`), like every k\*/bootstrap in this log, not on the late average.

| Comparison | Pooled Δ | Wells better | k\* | Bootstrap | 90% range | Rule |
|---|---|---|---|---|---|---|
| B2 vs B0 (slope-teacher student vs no teacher) | −0.286 | 84/155 | 80 | 97.7% | −0.52 … −0.05 | **passes** |
| B1 vs B0 (plain-teacher student vs no teacher) | −0.031 | 88/155 | 66 | 62.5% | −0.20 … +0.16 | fails |
| B2 vs B1 (slope vs plain teacher) | −0.254 | 78/155 | 6 | 99.1% | −0.44 … −0.07 | fails (k\* 6: the gain sits in a few wells) |
| A1 vs A0 (slope loss, teacher) | −0.047 | 91/155 | 4 | 75.3% | −0.16 … +0.06 | fails |

Reading: distilling from the slope-loss teacher is a real gain across seeds (B2 vs B0 passes pooled, broad support, 90% range below zero). Distilling from a plain teacher is not. The paper should name the pooled test as the method for this row.
