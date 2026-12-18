# State-of-the-art comparison for the TVT paper

Written 2026-12-05 on branch `claude/sota-analysis-e7e2f8`. CPU only: no GPU was used and nothing under
`ablation_study/` was changed (its `RESULTS_LOG.md` was only read).

## 0. How to read this file

- **Benchmark:** the fixed sorted 80/20 holdout of `kaggle_1st_place/solution`: the last 155 of the 773 labelled
  wells by id, 754,122 rows (every row where `TVT_input` is NaN). Pooled RMSE in feet, lower is better.
- **Metric labels** used in every table:
  - **late** = late-average RMSE, mean of the raw holdout evaluations over epochs 100–150 (`seq_NN_honest_curve.py`).
    The paper's main metric. For the 120-epoch AnchorCNN runs it is the mean over epochs 80–119 (the same last third).
  - **last** = the last checkpoint. No selection on the test wells, but one noisy draw.
  - **no-train** = methods with nothing to train (trackers, extrapolation). Their single number is already honest;
    any hyperparameters were tuned on training wells only.
  - **LB** = Kaggle private leaderboard (148 hidden wells). **CV** = a team's own cross-validation.
  - **reported (other data)** = a number from a paper on its own data and metric.
- **Noise:** two identical runs differ by 0.10–0.13 ft (students up to 0.34). Differences under 0.10 ft are unmeasured.
- **Seeds:** the paper's rows are seeds 1 and 2 (`ablation_study/RESULTS_LOG.md`). The October seed-7/11 runs are history.

## 1. Comparison table

### 1a. Measured on our benchmark (directly comparable)

| # | Method | Type | Source (file) | Metric | Number (ft) | By | Comparable? |
|---|---|---|---|---|---|---|---|
| 1 | Constant TVT (last known value carried forward) | naive | `sota/results/classical_baselines.json` | no-train | **15.14** (median well 10.22) | us (new) | yes |
| 2 | Flat layers (TVT + Z held constant) | naive physics | same | no-train | **107.19** (median well 86.39) | us (new) | yes |
| 3 | Dip extrapolation (TVT line from the prefix, tuned on train wells) | naive physics | same | no-train | **15.14** (tuning on train wells chose slope × 0, i.e. row 1) | us (new) | yes |
| 4 | DTW-style typewell matching (Viterbi over TVT offsets, GR misfit vs typewell) | classical correlation | same | no-train | **14.90** (median well 9.98; λ = 32 tuned on train wells) | us (new) | yes |
| 5 | Geo prior only (1st-place non-ML structural prior) | classical | `kaggle_1st_place/solution/results/0801_V2_ep150/holdout_metrics.json` (`pooled_rmse_geo_prior_baseline`) | no-train | 11.57 | us (existing) | yes |
| 6 | Particle filter, as shipped | Bayesian tracker | `kaggle2ndplace/runs/X_pf/pf_metrics.json` | no-train | 28.98 | us (existing) | yes |
| 7 | Particle filter, slope walk ×9 + drift calibration + per-well dip corrector | Bayesian tracker | `kaggle2ndplace/runs/X_pf_final/pf_metrics.json` | no-train | 13.07 | us (existing) | yes |
| 8 | Particle filter + sibling-well GR reference (best tracker) | Bayesian tracker | `kaggle2ndplace/runs/X_sibfull_w075_r{1,2}/pf_metrics.json` | no-train, 2 repeats | 12.08 / 11.95 | us (existing) | yes |
| 9 | HMM tracker (`anchor_hmm.py`) | Bayesian tracker | `kaggle2ndplace/TRAINING.md` ("~23 ft at its best setting so far") | no-train | ~23 (no metrics file) | us (existing) | yes, but untuned |
| 10 | AnchorCNN (2nd-place formulation, one 32 ft model, C geometry), seeds 1 / 2 | deep, path model | `kaggle2ndplace/runs/C_s{1,2}/train.log` → `sota/results/existing_numbers.json` | late (1-phase, ep 80–119) | 6.201 / 6.376 (mean 6.29) | us (existing) | yes (see note a) |
| 10' | same runs | | `kaggle2ndplace/runs/C_s{1,2}/holdout_metrics.json` | last, 8-phase TTA | 6.024 / 6.565 | us (existing) | yes |
| 10b | AnchorCNN as row 10 at the author's full budget (`--epoch-len 2300`), seeds 1 / 2 | deep, path model | `kaggle2ndplace/runs/C_s{1,2}_e2300/train.log` → `sota/results/existing_numbers.json` | late (1-phase, ep 80–119) | 6.875 / 6.393 (mean 6.63) | us (new, 2026-12-08) | yes |
| 10b' | same runs | | `kaggle2ndplace/runs/C_s{1,2}_e2300/holdout_metrics.json` | last, 8-phase TTA | 6.773 / 6.630 | us (new) | yes |
| 11 | ConvNeXt + AnchorCNN-with-PF-channels blend, one shrunk weight, cross-fitted over 5 well folds | deep ensemble | `kaggle2ndplace/TRAINING.md` §"State of play" | last (ConvNeXt `rb_v3_tta_ep150` 4.937 + AnchorCNN) | 4.852 | us (existing) | partly: last-checkpoint, TTA, and a 2-model blend |
| 11b | Ours (student) + AnchorCNN row 10b, same seed, one blend weight cross-fitted over 5 well folds, seeds 1 / 2 | deep ensemble | `kaggle2ndplace/runs/X_ens_paper_s{1,2}/` → `sota/results/ensemble_paper_s{1,2}.json` | picked (student `.pqt`) + last TTA (AnchorCNN) | 4.768 / 4.927 (student alone on the same files 4.803 / 4.998: −0.035 / −0.071) | us (new, 2026-12-08) | yes, but see note b |
| 12 | Original 1st-place recipe 0801_V2 (ConvNeXt-small U-Net), seeds 1 / 2 | deep, cost image | `ablation_study/RESULTS_LOG.md` rows 1, 9 (`small_s1`, `small_s2`) | late | 5.025 / 5.597 (mean 5.311) | us | yes |
| 13 | **Ours: slope-loss teacher (x_slope)**, seeds 1 / 2 | deep, cost image | `ablation_study/RESULTS_LOG.md` rows 2, 10 | late | 5.006 / 5.419 (mean 5.213) | us | yes |
| 14 | **Ours: FastViT student ← slope teacher**, seeds 1 / 2 | deep, distilled | `ablation_study/RESULTS_LOG.md` rows 5a, 13a | late | **4.916 / 5.142 (mean 5.029)** | us | yes |
| h1 | History: 0801_V2, seed 7 (team / local) | | `kaggle_1st_place/solution/results/0801_V2_ep150{,_local}` | late | 5.163 / 5.062 (mean 5.112) | us | yes, not paper seeds |
| h2 | History: x_slope, seeds 7 / 11 | | `results/x_slope_ep150`, `x_slope_s11_ep150` | late | 4.914 / 4.783 (mean 4.849) | us | yes, not paper seeds |
| h3 | History: FastViT ← x_slope_s11, seed 7 | | `results/cnx_fastvit_kd_xslope_ep150` | late | 5.053 | us | yes, not paper seeds |

The h-rows were recomputed with `seq_NN_honest_curve.py` on 2026-12-05 and match `EXPERIMENTS_2026-10.md`.

Notes.
- (a) AnchorCNN row 10 is **one** model of one family, trained for 120 epochs at `--epoch-len 1150`, roughly half the
  author's per-model sample budget (`TRAINING.md` calls `--epoch-len 618` "roughly a quarter"); the Kaggle submission averaged 30 checkpoints of two families with TTA. Row 10 is
  therefore a floor for the 2nd-place *method*, not the 2nd-place *system*. Its late average is over single-phase
  evaluations (no TTA), the same as ours (our late averages are raw, no TTA).
  Row 10b reran it at the author's full per-model budget (`--epoch-len 2300`, 2026-12-08, laptop D): no better
  (seed 1 +0.67 ft worse, seed 2 +0.02, i.e. level). The learning rate stays at 1e-3 to the last epoch, so more
  steps keep the weights moving rather than settling. Row 10 (half budget) stays the AnchorCNN figure we quote,
  because it is the better of the two for the rival.
- (b) Row 11b blends prediction files, and the student's `holdout_predictions.pqt` is its holdout-picked checkpoint
  (4.803 / 4.998, vs late average 4.916 / 5.142), so its absolute level is optimistic. What row 11b measures is the
  *gain from adding AnchorCNN*: −0.035 and −0.071 ft, both under the 0.10 ft noise floor, so unmeasured. The
  per-row BiGRU gate did worse than the single weight (4.935 / 4.950). The fitted AnchorCNN weight was only
  0.11–0.22 per fold. Using the answer at every row (an upper bound, not a method) would reach 3.88 / 3.86, so the
  two models do err on different rows, but nothing we fitted could tell which one to trust.
- Rows 6–9 were scored by `kaggle2ndplace/anchor_pf.py`, but the filter code itself is `rogii_champion/src/particle_filter.py`,
  reused unmodified (no stored `rogii_champion/` result is used). It was written to generate CNN input channels, not
  to predict alone. 3rd place's tuned HMM / PF scored 5.97 / 6.58 ft on *their* CV (row 19 below), so rows 6–9 are
  well below what a competition-grade tracker achieves. The paper must say so.
- Rows 1–4 (`sota/scripts/classical_baselines.py`): hyperparameters tuned on 120 random training wells (seed 0), never
  on the holdout. Tuning grids and choices are in `classical_baselines.json`. On the training wells: constant 14.09,
  flat 102.5, best dip line with a non-zero slope 42.1 (1000 ft window, slope × 1), DP 14.02 at λ = 32 (20.2 at λ = 0.5,
  where it jumps to the wrong repeated bed).
- `kaggle2ndplace/TRAINING.md` quotes "constant TVT_PS ... ~9.8 ft" with no metrics file behind it. Our measured value
  is 15.14 (prefix checked: contiguous, `TVT_input` = `TVT` on every prefix row). Two outside figures agree with ours
  rather than with 9.8: the silver tracker's "constant continuation 15.88 public" (report A15) and a public student
  repo's ~15.9 hold-last baseline (a different split). Use 15.14.
- k\* and bootstrap for the paper rows are in `RESULTS_LOG.md`. Rows 1–4 vs row 14 differ by 6+ ft and need no test.

### 1b. ROGII Kaggle leaderboard (same task and data, different wells: context, not comparable)

From the local copies of the write-ups (`1st.txt` … `5th.txt`) and `wellbore-ml-gaps/report.md` A14–A17.

| # | Team / method | Type | Metric | Number (ft) | Comparable? |
|---|---|---|---|---|---|
| 15 | 1st, weighted ConvNeXt U-Net ensemble | deep | CV / public / private | 4.627 / 5.980 / **5.639** | no: 148 hidden wells, different split |
| 16 | 1st, 0801_V2 alone (our base recipe) | deep | CV / public / private | 4.80 / 6.166 / 5.937 | no, but shows a ~1 ft CV-to-private gap |
| 17 | 2nd, AnchorCNN 2 families × 15 ckpt × TTA8 | deep path model | OOF / public / private | 5.140 / 6.146 / **5.802** | no |
| 18 | 3rd, 5 candidates (HMM, PF, 2 NNs, 1D SDF) + gate | hybrid | CV / public / private | 5.288 / 6.043 / **5.836** | no |
| 19 | 3rd, components: HMM / PF | classical trackers | CV / private | 5.970 / 6.229 and 6.583 / 6.725 | no; the best published non-deep trackers on this data |
| 20 | 4th, 3-pipeline ensemble | deep + GBM | CV / public / private | 4.998 / 5.452 / **5.870** | no |
| 21 | 5th, synthetic-data CNN (last six subs) | deep | CV / private | 4.844–4.940 / 5.835–5.993 | no |
| 22 | Silver structural tracker (u = TVT + Z, dip state) | classical | LOO-OOF / private | 5.507 / 8.354 | no; shows a 3.4 ft train-to-hidden gap |

### 1c. Published literature (different data or metric: reported, not comparable)

| # | Method | Type | Source | Data | Metric and number (as printed) | Code | Comparable? |
|---|---|---|---|---|---|---|---|
| 23 | DHGC: 1D-CNN window embeddings + scoring net + DP warping | deep correlation | Acharya et al., JMSE 14(1):66, 2026 (paper refs [29]=[39]) | GR of 8 Norwegian North Sea wells; 177,026 triplets; 89 unseen log pairs | Pearson 0.35 → 0.91; 88/89 aligned (98.9%); 3.16 s vs 25.83 s per pair (8.2× faster than DTW); DTW mean Pearson 0.96 vs 0.91 | not stated in the abstract | **no**: vertical-log depth matching with a monotone path; a lateral goes up and down the section, and there is no TVT RMSE |
| 24 | PF + reinforcement-learning geosteering robot (NORCE / UiS) | Bayesian + RL | Muhammad et al. 2024 (paper ref [15]); Comput. Geosci. / SPE J. 2025 (report A05, A07) | synthetic layer-cake geologies | reservoir contact 88.67% (RL + PF estimate) vs 66.84% (raw logs); median 77.3% over 1,000 runs, top 14% of GWC humans | partly | **no**: decision metric, synthetic data |
| 25 | Multi-modal direct inversion (MDN) | deep, multi-hypothesis | Alyaev & Elsheikh 2022 (paper ref [12]); report A09 | synthetic, one typelog | best-of-M MAE 1.13 cells (M=7) vs 2.34 (M=1), 0.5 ft cells | yes | **no**: oracle best-of-M on synthetic windows |
| 26 | Exact Bayesian network / DP geosteering | classical DP | Winkler 2017 (ref [16]); US 11180981; US 11480045 (report A04) | field / synthetic | no RMSE published | no | **no** |
| 27 | Stratigraphic misfit heatmaps, multi-solution tracking | classical | Gee 2019, Maus 2020 (refs [18], [19]) | field | no RMSE published | commercial | **no** |
| 28 | SMC (particle filter) geosteering | Bayesian | Veettil & Clark 2020 (ref [20]) | field | qualitative | no | **no** |
| 29 | Human experts (Geosteering World Cup) | human | Cheraghi et al. 2025 (ref [6]); report A02 | GWC 2021 | 14 of 329 participants scored ≥ 60% | n/a | **no**: different score |
| 30 | Mahto 2026 (Research Square preprint) | ridge on formation columns | report A13 | one well | 0.59 ft | — | **no, and not citable**: uses train-only formation columns (label leakage) |
| 31 | Stereo cost volumes (GC-Net [30]), soft-argmax, multi-hypothesis heads ([27], [28]) | general ML | report B01–B04 | image benchmarks | EPE / bad-pixel | yes | **no**: borrowed ideas only |

### 1d. Error bars and significance (added 2026-12-15)

**Well-level bootstrap** (`sota/scripts/bootstrap_table.py` → `sota/results/bootstrap_table.{json,log}`): the 155 wells
resampled with replacement 5,000 times, the same draws for every method (paired). Metric: pooled RMSE of the
prediction files on disk, i.e. picked checkpoint for the 1st-place family (optimistic by 0.06–0.19 ft), last + TTA8
for AnchorCNN (full budget; the half-budget runs kept no prediction file), single score for no-train methods.
"Gap" = method − student; "P" = share of draws in which the student is lower.

| Method | Seed 1: RMSE [95% CI] | gap [95% CI] | P | Seed 2: RMSE [95% CI] | gap [95% CI] | P |
|---|---|---|---|---|---|---|
| Student (ours) | 4.80 [4.14, 5.44] | — | — | 5.00 [4.28, 5.73] | — | — |
| 0801_V2 (1st-place recipe) | 4.78 [4.15, 5.38] | −0.03 [−0.41, +0.35] | 0.44 | 5.17 [4.39, 5.97] | +0.17 [−0.41, +0.73] | 0.73 |
| x_slope teacher | 4.82 [4.17, 5.48] | +0.02 [−0.30, +0.33] | 0.54 | 5.15 [4.28, 6.06] | +0.15 [−0.47, +0.80] | 0.66 |
| AnchorCNN, full budget | 6.77 [5.59, 7.91] | +1.97 [+0.94, +3.07] | 1.00 | 6.63 [5.41, 7.92] | +1.63 [+0.54, +2.84] | 1.00 |
| Geo prior | 11.57 [9.69, 13.57] | +6.77 [+4.96, +8.59] | 1.00 | same | +6.57 [+4.78, +8.38] | 1.00 |
| DTW-style typewell DP | 14.90 [12.82, 16.96] | +10.10 [+7.99, +12.22] | 1.00 | same | +9.90 [+7.92, +11.87] | 1.00 |
| Constant TVT (= tuned dip) | 15.14 [12.98, 17.30] | +10.34 [+8.13, +12.51] | 1.00 | same | +10.14 [+8.15, +12.04] | 1.00 |

Every individual interval is wide (±0.6–0.9 ft for the deep models) because a handful of wells carry most of the
squared error. The *paired* gaps are what decide: the student beats AnchorCNN and all classical methods in every draw,
and its gap to 0801_V2 and to its own teacher straddles zero on both seeds.

**Acceptance test, student vs 0801_V2** (the ablation's `seq_NN_robust_compare.py`, run read-only from
`ablation_study/pipeline`, output in `sota/results/compare_student_vs_0801V2/s{1,2}/`):

| Seed | 0801_V2 | Student | Δ | Wells better | k\* (bar ≥ 10) | Bootstrap (bar ≥ 90%) | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | 4.778 | 4.803 | +0.025 | 96/155 | 0 | 43% | REJECT |
| 2 | 5.173 | 4.998 | −0.174 | 92/155 | 4 | 72% | REJECT |

So student vs 0801_V2 is **not shown** by the paper's own rule. The student is lower on most wells, but each seed
has a few wells where it fails much worse than 0801_V2 (seed 1: `fdfd57da` 12.8 vs 6.6 ft, `d1457cc5` 9.7 vs 3.2;
seed 2: `f6d009f4` 15.1 vs 5.8).

### 1e. Cost: size, GFLOPs, memory, speed (2026-12-16)

Deep models: `sota/scripts/bench_all.py` → `sota/results/bench_all.{txt,json}`. All three in one process on an idle
GPU (0% load before the run), 5 interleaved rounds × 50 passes, median; a second full run 10 min earlier agreed within
15%. RTX 5060 Laptop (8 GB), torch 2.11. U-Nets get the fixed 16 × 345 × 400 input the pipeline builds per well;
AnchorCNN gets the real inputs of the holdout wells (all 336 columns wide). Classical: `sota/scripts/bench_classical.py`
→ `bench_classical.txt`, one CPU thread, file loading excluded.

| Model | Holdout RMSE (late avg, s1 / s2) | Params | Checkpoint | GFLOPs per well | GPU memory | ms per well, batch 1 (fp32 / bf16) | ms per well, batch 8 | Whole holdout (155 wells, batch 1) |
|---|---|---|---|---|---|---|---|---|
| **Student, FastViT-SA12 (ours)** | 4.92 / 5.14 | 12.2M | 48 MB | **39.8** | 151 MiB | **18.4 / 16.6** | **9.6** | **2.9 s** |
| 1st-place ConvNeXt-small U-Net (0801_V2; the x_slope teacher is the same network) | 5.03 / 5.60 | 53.6M | 205 MB | 129.0 | 311 MiB | 29.5 / 32.8 | 22.4 | 4.6 s |
| AnchorCNN (2nd place), network + DP decode | 6.20 / 6.38 | 3.7M | 15 MB | 7.8 + DP | 85 MiB | 185 / 187 | 23.9 | 28.7 s (×8 with its TTA) |
| ↳ AnchorCNN network alone | | | | 7.8 | | 19.8 / 22.0 | 4.6 | 3.1 s |
| DTW-style typewell DP (classical) | 14.90 | — | — | — (CPU) | — | 366 (CPU) | — | 58 s |
| Particle filter + siblings (classical) | 11.95–12.08 | — | — | — (CPU) | — | ~58 (CPU, other laptop) | — | 9 s (`X_sibfull_w075_r1/pf.log`) |
| Constant / dip line | 15.14 | — | — | — | — | < 0.2 (CPU) | — | < 0.1 s |

Read it this way:
- **Student vs 1st-place U-Net:** 4.4× fewer parameters, 3.2× fewer GFLOPs, half the GPU memory, 1.6× (batch 1) to
  2.3× (batch 8) faster, for the same accuracy (§1d). The ablation's own clean run (2026-11-28) found 1.9–2.1× at
  batch 1; the GPU is small enough that per-call overhead blunts the gap at batch 1.
- **AnchorCNN** has by far the cheapest network (7.8 GFLOPs, 3.7M parameters) but its exact dynamic-programming
  decode runs serially over columns and dominates: 10× the student's time per well at batch 1. Batched, the decode
  amortises (24 ms per well at batch 8, close to the U-Net). Its reported scores also use 8-phase TTA, which multiplies
  all of that by 8. FLOP counting covers convolutions and matmuls only, so the DP is not in its GFLOPs.
- **Classical trackers** are not cheaper in practice: our DP tracker takes 366 ms per well on one CPU thread, and the
  particle filter ~58 ms, for 6–10 ft worse error.
- Not timed for any model: the CPU work shared by a whole family (the 1st-place geo prior and input building;
  AnchorCNN's input building is 4.1 ms per well, `speed_anchorcnn.txt`).

## 2. Where our method stands (verdict)

In plain words:

1. **Every learned cost-image model beats every classical method on our benchmark by more than 6 ft.** The best
   no-train methods are the geo prior (11.57), the tuned particle filter with sibling references (11.95–12.08) and
   the DTW-style typewell tracker (14.90). Constant TVT is 15.14. Our models are at 4.9–5.4. Reading GR against the
   typewell barely helps a classical tracker on its own (14.90 vs 15.14, −0.24 ft), because these laterals have
   repeated beds: a tracker that follows GR jumps between look-alike beds. The cost image plus a network
   is what resolves those repeats.
2. **Against the strongest deep rival we could score on the same wells and seeds, the published 2nd-place
   formulation (AnchorCNN), our student is better by about 1.3 ft late average** (seed 1: 4.916 vs 6.201; seed 2:
   5.142 vs 6.376). That gap is ten times the noise floor. Caveat: one AnchorCNN model, not the 30-checkpoint
   2nd-place system. Training it at the author's full per-model budget did not close the gap (6.875 / 6.393, row 10b).
   Blending AnchorCNN into our student adds under 0.10 ft (row 11b), so the second-place family does not
   carry information our model can use with a simple blend.
3. **Against the 1st-place recipe it was built on (0801_V2, the competition winner's base model), the student
   ties: it is *not* shown to be more accurate.** Its late average is lower on both paper seeds (4.916 vs 5.025,
   5.142 vs 5.597; mean 5.029 vs 5.311), but the ablation's own acceptance test says no (§1d, run 2026-12-15 with
   `seq_NN_robust_compare.py` on the picked-checkpoint files): seed 1 is a tie (4.803 vs 4.778, k\* = 0, the student
   better in 44% of bootstrap draws), seed 2 favours the student (4.998 vs 5.173) but only k\* = 4 and 73% (the bar
   is k\* ≥ 10 and ≥ 90%). The student does win on more wells (96/155 and 92/155), but loses a few badly. So the
   paper should say "matches the 1st-place model at a third of its GFLOPs", not "better". The teacher-vs-control gain
   (slope loss) is also *not* shown on seeds 1/2 (`RESULTS_LOG.md`, ablation A).
4. **We cannot claim "state of the art on the ROGII leaderboard".** The hidden-test labels are not public, so our
   models have no private-LB score, and leaderboard numbers (1st place 5.639) sit on different wells, with a 0.55–1.0 ft
   CV-to-private gap in every top-five write-up (1st 4.627 → 5.639, 2nd 5.140 → 5.802, 3rd 5.288 → 5.836,
   4th 4.998 → 5.870, 5th 4.844 → 5.835). The defensible claim is narrower: *on a fixed, fully reproducible 155-well holdout,
   our distilled model matches the competition's 1st-place model within noise with a third of its operations and up to half its time, and is
   significantly more accurate than the 2nd-place formulation and every classical method we could run.*
   §1d shows the student's lead over AnchorCNN and the classical methods holds in every bootstrap draw.
5. **Honest weakness of the classical side:** our classical trackers are research-grade, not competition-grade.
   3rd place's tuned HMM and PF reached 5.97 and 6.58 ft on *their* CV (6.23 / 6.73 private). A reviewer may ask
   for a stronger tracker; the answer is that those are reported in Table 1b as context and that no competition-grade
   tracker code was released (`codeofSolutions.txt` lists inference notebooks for 1st–3rd only).

## 3. Draft text for the paper

**Superseded (2026-12-18):** the text in the manuscript is `sota/comparison_section.tex` (three seeds, the paper's k\*/bootstrap
rule from `sota/scripts/compare_paper_rule.py`). The draft below is kept for its literature notes only.

Citation keys: numbers in brackets are the draft's existing references. New references are marked [N#] and listed
at the end of this section. **The draft cites DHGC twice ([29] and [39] are the same paper): merge them.**

### 3.1 Related work: additions

> **Learned depth correlation.** Classical well-to-well correlation aligns logs with dynamic programming,
> from dynamic depth warping [38] to constrained variants of DTW. DHGC [29] replaces DTW's sample-level
> distance with a learned cost: a 1D CNN embeds gamma-ray windows, a scoring network rates window pairs, and
> dynamic programming extracts a monotone warping path. Trained on eight Norwegian North Sea wells, it raised
> the mean Pearson correlation of 89 unseen log pairs from 0.35 to 0.91 and ran 8.2× faster than DTW, while DTW
> itself still reached a higher mean correlation (0.96). These methods assume a monotone mapping between two
> vertical logs. A horizontal lateral, by contrast, moves up and down through the same beds, so its path through
> the typewell is not monotone and repeated beds create several equally good matches.
>
> **The ROGII benchmark.** The ROGII wellbore-geology competition [32] released 773 labelled laterals and made
> the task a public benchmark. Its leading solutions split into two families. The first family draws the lateral
> and the typewell as a two-dimensional cost image and regresses TVT with a convolutional U-Net; the winning
> solution [N1] is of this kind and is the base of our pipeline. The second family models the path explicitly:
> the 2nd-place AnchorCNN [N2] predicts a distribution over moves per column and decodes it with dynamic
> programming, and the 3rd-place team [N3] gated five candidate trajectories from hidden Markov models,
> particle filters and neural networks. Each of the top five solutions scored 0.55–1.0 ft worse on the 148 private wells
> than on its own cross-validation, which shows how strongly a small test set and a shifted well population
> limit what a leaderboard can resolve.
>
> **Sequential Bayesian geosteering.** Particle filters remain the main probabilistic tool [15], [20], and recent
> work couples them with reinforcement learning to choose steering actions [9], [15]. These studies use synthetic
> layer-cake geologies and score reservoir contact rather than depth error, so their accuracy cannot be compared
> with TVT regression directly.

### 3.2 Comparison section (new subsection, before or after the ablation results)

> **Comparison with existing methods.** We scored every method we could run on the same fixed holdout
> (155 wells, 754,122 rows, pooled RMSE; Table X). Methods that need no training are scored once, with any
> hyperparameter tuned on training wells only. Trained models are scored by their late-average RMSE over epochs
> 100–150 on seeds 1 and 2.
>
> Classical methods are far behind. Holding the last known TVT gives 15.14 ft, and assuming flat beds gives
> 107 ft, because these laterals follow dipping formations. Extrapolating the dip of the known section never
> beat a constant on the training wells. A dynamic-programming tracker that matches the lateral gamma ray to the
> typewell, the classical correlation approach [38], gains only 0.24 ft over the constant (14.90 ft): it cannot tell
> repeated beds apart. The strongest no-train methods available to us, a structural geo prior and a particle
> filter with sibling-well references, reach 11.57 and 11.95–12.08 ft.
>
> Among learned models, the 2nd-place AnchorCNN formulation [N2], retrained on the same split and seeds,
> scores 6.20 and 6.38 ft (6.88 and 6.39 ft at twice the training budget). The original 1st-place recipe [N1] scores 5.03 and 5.60 ft. Our distilled
> FastViT student scores 4.92 and 5.14 ft. It is lower than the 1st-place model on both seeds, but the difference
> does not pass our acceptance test (it rests on a few wells), so we report the two as equivalent; the student
> reaches that accuracy with 4.4× fewer parameters, 3.2× fewer operations (40 vs 129 GFLOPs per well) and half the
> GPU memory, and runs 1.6–2.3× faster (18 vs 29 ms per well at batch 1). The AnchorCNN has a smaller network but
> needs 185 ms per well, almost all of it in its dynamic-programming decode. Its lead over the AnchorCNN
> (1.6–2.0 ft) and over every classical method holds in all 5,000 well-level bootstrap resamples. Blending the AnchorCNN into our student with a cross-fitted weight
> changes its RMSE by less than 0.1 ft on either seed. We do not report leaderboard scores for our models: the private test
> labels are not public, and Table Y lists the published leaderboard results as context only.

(Table X = §1a rows 1–14; Table Y = §1b. Before submission, re-read every leaderboard number against the live
write-ups. Timings are §1e.)

### 3.3 New references

- [N1] Ruby, "1st Place Solution," ROGII Wellbore Geology Prediction, Kaggle, 2026.
  https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/1st-place-solution
- [N2] Bilzard, "2nd Place Solution: AnchorCNN — Conditional Probabilistic Path Modeling," Kaggle, 2026.
  https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/2nd-place-solution-anchorcnn-conditional-probab
- [N3] Takoi and tereka, "3rd Place Solution," Kaggle, 2026.
  https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/3rd-place-solution

Not added, on purpose: Mahto 2026 (label leakage, §1c row 30). The NORCE 2025 RL papers are summarised in
`wellbore-ml-gaps/report.md` A05/A07, but I did not read their full text in this pass; check their numbers in the
source before citing any of them.

## 4. GPU experiments (run 2026-12-08 on laptop D, after the ablation queue finished)

1. **AnchorCNN at full budget on seeds 1 and 2** → row 10b. From `kaggle2ndplace/`, ~41 s/epoch, ~1.4 h per run
   (needs `polars` in the venv and the EfficientNet-B0 weights in `kaggle2ndplace/cache/`):
   ```bat
   python anchor_train.py --data <solution\data\train> --out runs/C_s1_e2300 --row 1.0 --n-move 5 --epoch-len 2300 --epochs 120 --eval-every 5 --tta 8 --seed 1
   python anchor_train.py --data <solution\data\train> --out runs/C_s2_e2300 --row 1.0 --n-move 5 --epoch-len 2300 --epochs 120 --eval-every 5 --tta 8 --seed 2
   ```
   Then `python sota/scripts/collect_existing.py` for the late average.
2. **Paper-seed blend, ours + AnchorCNN** → row 11b. CPU, ~2 min per seed; the student files are only read:
   ```bat
   python anchor_ensemble.py --anchor runs/C_s1_e2300/holdout_predictions.pqt --convnext <ablation_study\pipeline\results\cnx_fastvit_kd_xslope_s1_ep150\holdout_predictions.pqt> --data <solution\data\train> --out runs/X_ens_paper_s1
   ```
   (same for s2). Not run: the blend with the half-budget row-10 models; given weights of 0.11–0.22 and gains
   under 0.10 ft here, it is unlikely to change the conclusion.
3. A **learned correlator in the DHGC style** is not proposed: its monotone warping path does not fit a lateral
   (§1c row 23), so a fair port would be a new method, not a baseline.

## 5. Reproducing

From the worktree root, with main's venv (`C:\Users\Aadinarayan R\Desktop\CSE\projects\Erudition\.venv\Scripts\python.exe`):

```bat
python sota\scripts\classical_baselines.py --selftest
python sota\scripts\classical_baselines.py --data "C:\Users\Aadinarayan R\Desktop\CSE\projects\Erudition\kaggle_1st_place\solution\data\train" --out sota\results
python sota\scripts\collect_existing.py
cd kaggle_1st_place\solution
python seq_NN_honest_curve.py results\0801_V2_ep150 results\0801_V2_ep150_local results\x_slope_ep150 results\x_slope_s11_ep150 results\cnx_fastvit_kd_xslope_ep150
```

Outputs: `sota/results/classical_baselines.json` (tuning grid, chosen parameters, holdout scores),
`classical_baselines_per_well.csv` (per-well RMSE for each method), `classical_baselines.log`,
`existing_numbers.json` (every collected number with its source file).
