# HijackSim: Can a Painted Square Hijack a Self-Driving Model?

**Author:** Mark Crisci
**Course:** Deep Learning final project, New College of Florida (2026)
**Final report:** [`report/HijackSim_Report.docx`](report/HijackSim_Report.docx)
**Final presentation:** [`presentation/Deep Learning Pres.pptx`](presentation/Deep%20Learning%20Pres.pptx) (as presented, with both driving videos embedded)

---

## Overview

I trained deep networks to steer a car from its front camera by imitating my own driving in the Donkey Car
simulator, compared them against a traditional benchmark, and then asked three questions:

1. **Imitation:** how accurately does each model copy my steering on held-out laps?
2. **Driving:** can it actually drive the car itself, including on two tracks it never saw?
3. **Robustness:** can an optimised pattern painted on the road (an adversarial patch) steer it off the road, and does
   training with road patches defend against it?

The main finding: offline accuracy was a poor guide to driving. The model with the lowest validation error finished
none of its unseen-track launches, while the CNN+GRU model (G), with half a second of memory, finished all four. On
the unseen tracks G cut the benchmark's steering error by 47%.

## What the project does

1. **Records** my own gamepad driving in the simulator (camera frames, 28 telemetry fields, steering): Bronze.
2. **Cleans** every frame with a written keep/drop reason: Silver.
3. **Splits** by whole lap with a gap and leakage checks, and packs images and labels: Gold.
4. **Trains** a gradient-boosted-trees benchmark and six neural networks (CNN and CNN+GRU variants).
5. **Drives** each model in closed loop in the simulator, scoring laps and resets.
6. **Attacks** the models with an optimised road patch (and a same-size random control), and tests two defences.
7. **Tests once** on two sealed tracks with a protocol frozen beforehand (`configs/test_sheet.toml`).

## Architecture at a glance

| Stage | Code | Output |
|---|---|---|
| Bronze: raw capture | `hijacksim/bronze/` | `data/bronze/<track>/<session>/` (manifest per session) |
| Silver: cleaning with reasons | `hijacksim/silver/` | `data/silver/<run>/frames.csv.gz`, `docs/data_quality/silver_report_*.md` |
| Gold: lap split, labels, leakage checks | `hijacksim/gold/` | `data/gold/<run>/index.csv.gz` (+ image array, external), `docs/data_quality/gold_report_*.md` |
| Benchmark | `hijacksim/baseline/` | `runs/baseline/<run>/`, `docs/results/baseline_*.md` |
| Neural networks | `hijacksim/model/` | `runs/cnn/<run>/`, `docs/results/model_comparison.md` |
| Closed-loop driving | `hijacksim/drive/` | `runs/drive/<run>/` |
| Attack and defence | `hijacksim/attack/` | `runs/attack/`, `runs/attack_drive/`, `docs/results/attack.md` |
| Frozen test | `hijacksim/evaluate/` | `runs/test/`, `docs/results/test.md` |
| Post hoc analyses (after the test) | `tools/` | `runs/explore/`, `docs/results/*.md` |

```mermaid
flowchart LR
  A[Gamepad driving in the simulator] --> B[Bronze: raw frames + telemetry]
  B --> C[Silver: keep/drop with reasons]
  C --> D[Gold: lap split, labels, leakage checks]
  D --> E[Benchmark: lane features + gradient-boosted trees]
  D --> F[CNNs A, B, C, R, D and CNN+GRU G]
  F --> G[Closed-loop driving]
  F --> H[Adversarial patch attack + defences]
  E --> I[Frozen test on two sealed tracks]
  G --> I
  H --> I
```

## Dataset

I recorded every frame myself with a gamepad in the Donkey Car simulator (v25.10.06): no downloaded dataset.

| Split | Frames | Tracks |
|---|---|---|
| Recorded, training tracks | 156,346 | generated_track, mountain_track, generated_roads, warehouse, circuit_launch |
| Training (Gold) | 120,212 | the five training tracks |
| Validation (Gold) | 26,603 | whole laps held out from the same tracks |
| Test | 36,873 | mini_monaco, warren: recorded only after the test sheet was frozen |

**Task:** from the car's camera (one frame, or the last ten), predict my steering 0.3 s later (6 frames at 20 Hz), from
−1 (full left) to +1 (full right). A supervised regression problem.

## Data pipeline: Bronze, Silver, Gold

- **Bronze** keeps every frame losslessly with a checksum, the telemetry and my steering. Raw data is never edited;
  `hijacksim/bronze/recover.py` finishes a session whose recorder died, without changing data.
- **Silver** (run `20261114T020541Z`; test tracks `20261120T162038Z`) keeps or drops every frame with a reason (not
  moving, collision, reset, off-road, duplicate). Nothing is deleted. Reports: `docs/data_quality/`.
- **Gold** (run `20261114T020630Z`) splits by whole lap with a 1-s gap, shifts the label by the reaction delay, packs
  the images and runs the leakage checks. Report: `docs/data_quality/gold_report_20261114T020630Z.md`.

## Exploratory data analysis

![Steering labels and frames per track](docs/figures/deck48/slide_eda.png)

- My steering is lopsided: 72% of training labels are straight (within 0.3 of centre), 21% right turns and only 7%
  left turns; 31% are exactly zero (the gamepad at rest).
- Each training track gives 26–32 thousand frames, so no single track dominates.
- That imbalance is why I tested mirror-flip augmentation and why errors are analysed by turn direction.

## Leakage prevention

1. Train and validation are split by **whole lap** with a 1-s gap, never by frame: neighbouring frames are nearly
   identical.
2. Input normalisation uses the mean and standard deviation of **each model's own training frames** only.
3. The two test tracks were recorded only **after** the test sheet (models, checkpoints, metrics, reading rule) was
   committed; the weights' SHA-256 are in `configs/test_sheet.toml`, and the test runner refuses to run if they don't
   match or if a complete test run already exists. The test was run once.
4. Everything analysed after the test is labelled post hoc or exploratory and lives in `runs/explore/`.

## Models

Every network started from random weights with the same recipe; none was fine-tuned from another.

| Model | What it asks | Architecture | Selected run (lowest validation MAE) |
|---|---|---|---|
| Benchmark | The floor to beat | 34 lane features (HSV masks for the yellow and white lines in 6 bands) → scikit-learn `HistGradientBoostingRegressor`; beat ridge regression (0.085 vs 0.126) | `runs/baseline/20261114T020900Z` |
| A | Can a CNN beat it? | PilotNet CNN on one frame, two main tracks | `20261114T161843Z_A_s2` |
| B | Does more scenery help? | the same CNN on all five training tracks | `20261114T162059Z_B_s1` |
| C | Variety or amount? | five tracks cut to A's frame count | `20261114T162549Z_C_s0` |
| G | Does memory help? | B's CNN on each of the last 10 frames, read by a 64-unit GRU | `20261115T182647Z_G_s2` |
| R | Defence: random road paint | B + random-noise road patches on half of every batch | `20261120T125720Z_R_s0` |
| D | Defence: adversarial training | B + adversarial patches re-optimised during training | `20261120T130454Z_D_s1` |

- **PilotNet** (Bojarski et al., 2016): conv 24-36-48 (5×5, stride 2), conv 64-64 (3×3), no pooling, dense
  100-50-10-1, ELU; 386,619 parameters. **G:** the same convolutions and dense 100 per frame, a GRU (64 units) over
  the 10 frames (0.5 s), head 50-10-1; 416,691 parameters.
- **Why a CNN:** shared convolution filters find local features such as lane edges anywhere in the image with far
  fewer weights than a dense layer. **Why a GRU:** one frame cannot show whether the car is drifting toward the edge
  or coming back; a gated memory over the last ten frames can.

## Training

| Learned (by backpropagation + AdamW) | Chosen before training (hyperparameters) |
|---|---|
| All weights and biases: 386,619 (CNN) / 416,691 (CNN+GRU, including the GRU gates) | Loss: mean squared error. Metric: mean absolute error (MAE) |
| | Optimiser: AdamW, learning rate 0.001, weight decay 0.0001 |
| | Scheduler: ReduceLROnPlateau, factor 0.5, patience 2 (halves on the 3rd epoch in a row without improvement) |
| | Batch 256; at most 40 epochs; early stopping after 6 epochs without improvement |
| | Dropout 0.3 before the dense 100 and 50 (G: before the per-frame 100 and the 50) |
| | Augmentation: brightness ×0.7–1.3, contrast ×0.8–1.2; no mirror flip |
| | Input: 80×160 crop (sky removed), per-channel normalisation; seeds 0, 1, 2 |

**Selected by validation, not tuned:** the kept epoch (lowest validation MAE; saved as `model_best.pt`) and the seed
(three per model; the lowest validation MAE drives). Kept epochs of the selected seeds: A 9 of 15, B 8 of 14,
C 12 of 18, G 5 of 11, R 9 of 15, D 4 of 10. No batch normalisation, pretrained weights, gradient clipping or turn
weighting.

![G seed 2: training and validation curves](docs/figures/deck48/slide_curves_G.png)

## Diagnostics

- **Training curves:** training error kept falling after G's epoch 5 while validation error did not; early stopping
  waited 6 more epochs and kept epoch 5.
- **Mirror flip, a bad augmentation:** flipping frames and steering helped A offline by 0.0006 MAE, but a mirrored
  right-lane frame shows left-lane driving: the flip-trained car spent 60.9% of a generated_track lap outside my lane
  band, on the left (no flip: 9.6%). I removed it.
- **Error by turn (B, 10,584 frames):** straight driving 0.048 (benchmark 0.058), hard right 0.149, hard left 0.292
  on only 91 frames. Errors lean toward zero: the network under-steers on rare sharp turns.
- **Does G use its memory? Yes:** replacing the 10-frame window with the current frame repeated raises G's error in
  all three seeds (0.0756 → 0.0787, 0.0759 → 0.0810, 0.0769 → 0.0817); G also steers more smoothly than B.
- **Seeds:** B 0.0764 ± 0.0005, G 0.0762 ± 0.0007 on their own validation laps; G − B = −0.0002 ± 0.0004, within seed
  noise.
- **Learning rate and dropout (checked after the test, B, 3 seeds each; `docs/results/hparam_check.md`):**
  0.0001–0.001 ≈ 0.0765; 0.003 slightly lower (0.0755 ± 0.0006); 0.01 failed to learn; dropout 0% worse, 50% slightly
  lower. A sensitivity check, not a search; nothing was changed.

Details: `docs/results/model_comparison.md`.

## Results

![Validation error, unseen-track error and driving](docs/figures/v4/report_main_results.png)

| Measure | Benchmark | A | B | C | G | R | D |
|---|---|---|---|---|---|---|---|
| Validation MAE, same 10,584 frames (selected seed) | 0.0855 | 0.0780 | 0.0780 | 0.0797 | 0.0806 | 0.0774 | 0.0786 |
| Unseen-track MAE, 36,873 frames (mean of 3 seeds) | 0.138 | 0.100 | 0.089 | 0.093 | 0.075 | 0.097 | 0.115 |
| Unseen-track launches finished (of 4) | not a driver | 2 | 2 | 0 | 4 | 0 | not driven |

**Chosen model against the benchmark (paired, same frames, intervals resample whole laps):**

| | Benchmark | G (CNN+GRU) | Difference (95% interval) |
|---|---|---|---|
| Validation, training tracks | 0.0855 | 0.0806 | −0.0049 (−6%) [−0.0077, −0.0026] |
| Frozen test, unseen tracks | 0.138 | 0.073 | −0.065 (−47%) [−0.073, −0.057] |
| Driving the unseen tracks | not a driver | 4 of 4 launches, 0 resets | |

The pre-registered primary comparison was B against the benchmark: −0.055 [−0.062, −0.049] on the unseen tracks.
17 of the 18 network seeds beat the benchmark there (the exception is an adversarially trained D seed).

**Was the extra complexity justified?** The CNN over the benchmark: a small gain on familiar tracks (6–9%), a large
one on unseen tracks (28–46%). The GRU over the CNN: nothing offline, but the only model to finish every unseen
launch. Each model drove 2 launches per unseen track with one seed, so 4 of 4 against 0 of 4 is suggestive, not proof.

### Adversarial patch

![What the patch did, scene by scene](docs/figures/deck48/slide_attack_scenes.png)

- A 3×3 patch optimised by gradient descent on its pixels through the frozen network (expectation over
  transformation) and drawn into the camera image with the simulator camera's measured geometry. A same-size random
  patch is the control, met in the same simulator scene.
- Encounters (B and G, start-line design): a reset before the next patch at 14 of 25 adversarial encounters against
  0 of 40 random; 3 of 25 within the pre-registered 3 s. A 1×1 patch did nothing.
- Lap level, all 16 attack launches: attacked laps failed 32 of 42 times, laps without the patch 22 of 133 (all 22 in
  two scenes that failed every lap). The patch introduced failures in 5 of 12 start-line scenes, made an existing
  failure about 25 s earlier in one, changed nothing in one, and in five nothing failed (launch-level sign test
  p = 0.0625). Per model, start-line attacked vs comparison laps: B 6/10 vs 12/33, G 8/10 vs 0/30, D 6/6 vs 10/17,
  R 0/4 vs 0/14. Details: `docs/results/attack.md`, `docs/results/attack_outcome_audit.md`.
- **Defences:** R (random road paint) had 0 of 15 attack-caused resets with no accuracy cost, but swung wide on all 4
  attacked laps and did not hold on an unseen track. D (adversarial training) failed a corner with nothing on the road
  in 2 of 3 scenes and was rejected by the success rule set before training.

### Safety monitoring (follow-up)

The two telemetry monitors (the runner's off-road rule and a height-and-roll rule) detect the consequences of unsafe
driving, not the attack: on 33 blind-labelled lane departures they fired 1.05–4.05 s after the departure began, never
before; height-and-roll warned before 7 of 10 collisions; prevention was never tested; of 26 alarms with no failure after them, 18 look like real edge excursions and 8 are
ambiguous (an AI-assisted retrospective reading of the front-camera frames, not blind human labels), so zero confirmed false alarms,
not a demonstrated zero rate. Details: `docs/results/monitor_safety_eval.md`, `monitor_followup.md`,
`frame_level_departure_eval.md`.

## Limitations

- The patch is drawn into the camera image, not rendered in the world; the attacker knows the weights (white box);
  a 3×3 patch is a large painted square, not a sticker.
- Few launches: laps inside one launch are near-replays, so the launch is the unit of evidence.
- Simulation only; the monitors rely on simulator-only signals calibrated to one track.
- G was not retrained with the defence.

## Lessons learned

- Offline error picks weights, not models: the lowest validation error never finished an unseen track.
- An augmentation can improve offline error and still break driving (the mirror flip).
- Temporal context (the GRU) mattered in closed loop even when it did not show in validation MAE.
- Report the complete population first, then restricted comparisons, with the launch as the unit.

## Repository layout

```text
HijackSim_Final/
├── README.md
├── pyproject.toml, uv.lock     # Python 3.11, PyTorch 2.14.1 (CUDA 13.0), pinned with uv
├── hijacksim/                  # the pipeline package
│   ├── bronze/  silver/  gold/ # medallion data pipeline
│   ├── baseline/               # lane features + gradient-boosted trees
│   ├── model/                  # PilotNet CNN, CNN+GRU, training, cross-evaluation, model report
│   ├── drive/                  # closed-loop driving in the simulator
│   ├── attack/                 # camera calibration, patch rendering and optimisation, attack drives, defence
│   └── evaluate/               # the single frozen test and its report
├── repairbench/                # departure-evaluator extension used for the monitoring follow-up (report §4.6–4.8)
├── configs/                    # one settings file per stage, including the frozen test sheet
├── tests/                      # unit tests (no simulator needed)
├── tools/                      # camera-calibration probe and the post hoc analysis scripts
├── data/                       # Bronze/Silver/Gold manifests, Silver frame tables, Gold split index
├── runs/                       # run manifests, metrics, histories, selected checkpoints, patches, post hoc results
├── docs/
│   ├── data_quality/           # Silver and Gold reports
│   ├── results/                # generated results reports
│   └── figures/
├── report/HijackSim_Report.docx
└── presentation/Deep Learning Pres.pptx
```

## Setup

Requirements: Windows, Python 3.11, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU (the lock file pins PyTorch 2.14.1
built for CUDA 13.0, needed for RTX 50-series cards). Developed on an RTX 5070 (12 GB).

```bash
uv sync
```

**Simulator:** download
[`DonkeySimWin.zip` v25.10.06](https://github.com/tawnkramer/gym-donkeycar/releases/download/v25.10.06/DonkeySimWin.zip),
check its sha256 is `75bad63a38aa6467b35d99ac4fe0590858b35c2a454ab0a13ffb008e092180a5`, unzip it into
`sim/DonkeySimWin_v25.10.06/`, open it and leave it on the main menu. `gym-donkeycar` comes from GitHub (the PyPI build
is too old for this simulator).

## Data and large artifacts

Included in this repository:

| Artifact | Path | Size |
|---|---|---|
| Selected checkpoints (6) + validation predictions | `runs/cnn/<selected run>/model_best.pt`, `predictions_val.csv.gz` | about 1.6 MB each + 0.2–0.5 MB |
| Benchmark model | `runs/baseline/20261114T020900Z/model.pkl` | 1.1 MB |
| Attack and defence patches | `runs/attack/20261116T055700Z_v2/`, `runs/attack/20261120T131146Z_defence/` | 14 KB each |
| Silver frame tables (keep/drop with reasons) | `data/silver/<run>/frames.csv.gz` | 21 MB, 26 MB |
| Gold split index (frame, lap, split, label) | `data/gold/20261114T020630Z/index.csv.gz` | 12.7 MB |
| Every run's manifest, metrics and training history | `runs/**/manifest.json`, `metrics.json`, `history.csv` | small |

Kept outside the repository (too large for git; each run's `manifest.json` records its inputs, and the weights'
SHA-256 are in `configs/test_sheet.toml`):

| Artifact | Size on disk | Needed for | Access |
|---|---|---|---|
| Bronze camera frames and telemetry (`data/bronze/`) | 6.9 GB | rebuilding Silver and Gold | download below |
| Gold image array (`data/gold/20261114T020630Z/images_uint8.npy`) | 8.5 GB | retraining and offline scoring | rebuild from Bronze (below), or available on request |
| All run outputs (`runs/`: other seeds' weights, telemetry, camera frames, logs) | 76 GB | re-scoring other seeds, re-running the post hoc analyses |
| Videos (`media/`) | 1.7 GB | presentation clips (already embedded in the presentation) |

The run outputs and videos are available on request.

### Downloading the Bronze dataset

The complete raw dataset (my recorded driving on all seven tracks: camera frames, telemetry, steering and session
manifests; 193,874 files, 6.96 GB) is shared as `HijackSim_Bronze.zip`:

**[HijackSim_Bronze.zip on Google Drive](https://drive.google.com/drive/folders/1H7jbh3yYOwiYwEh3eB9cElZEwKPFvx2C?usp=drive_link)**

Paths inside the zip start at `data/`. Extract it at the repository root so the files land in `data/bronze/<track>/<session>/`:

```powershell
Expand-Archive -Path HijackSim_Bronze.zip -DestinationPath .
```

### Rebuilding Silver and Gold from Bronze

The precomputed Gold image array (8.5 GB) is available on request. To rebuild it, run the existing pipeline from the
repository root after extracting Bronze:

```bash
uv run python -m hijacksim.silver.build   # clean every Bronze session, write data/silver/<run>/ and the Silver report
uv run python -m hijacksim.gold.build     # split by lap, shift labels, pack images, run leakage checks, write the Gold report
```

Each build writes a new timestamped run folder and its data-quality report in `docs/data_quality/`; compare its frame
counts with the included reports for Silver `20261114T020541Z` and Gold `20261114T020630Z`.

Without the external data you can still: run the tests, drive the selected checkpoints in the simulator, re-run the
attack drives with the included patches, and recompute validation metrics from the included predictions and Gold index.

What you cannot reproduce without it:
- **Rebuilding Silver and Gold, retraining any model, or re-scoring offline** (validation or the frozen test): these
  need the Bronze frames or the Gold image array.
- **Scores for the non-selected seeds:** only the six selected checkpoints are included.
- **The post hoc analyses** in `tools/` (lap-level attack audit, monitor evaluation, frame-level scoring, learning-rate
  and dropout check): they read telemetry and labels from the external run outputs; their saved results are in
  `runs/explore/` and `docs/results/`.
- **The exact closed-loop numbers:** the simulator draws a new random scene at every launch, so new drives repeat the
  method, not the identical laps; the reported counts come from the saved runs.
- **The frozen test** ran once and refuses to run again by design; its results are in `runs/test/` and
  `docs/results/test.md`.

## How to reproduce

```bash
# 1. record (gamepad: left stick steers, triggers throttle/brake; A record/pause, B reset, View/Menu save and quit)
uv run python -m hijacksim.bronze.record --track generated_track

# 2. clean, split and check for leakage (writes the data-quality reports)
uv run python -m hijacksim.silver.build
uv run python -m hijacksim.gold.build

# 3. benchmark and networks (3 seeds each; rewrites docs/results/model_comparison.md)
uv run python -m hijacksim.baseline.train
uv run python -m hijacksim.model.train --model A     # also B, C, G (CNN+GRU), R, D
uv run python -m hijacksim.model.cross_eval

# 4. closed-loop driving (starts and restarts the simulator; training tracks only)
uv run python -m hijacksim.drive.closed_loop --models A B C G

# 5. adversarial patch: calibrate the camera, optimise, drive past the patches, report
uv run python tools/cam_calib_probe.py --step grid
uv run python tools/cam_calib_probe.py --step down
uv run python -m hijacksim.attack.calibrate
uv run python -m hijacksim.attack.patch --sides 1.0 2.0 3.0 --placement placement_v2
uv run python -m hijacksim.attack.drive --models B G
uv run python -m hijacksim.attack.report

# 6. the single frozen test (each step runs once; it refuses to run again)
uv run python -m hijacksim.evaluate.test_run offline
uv run python -m hijacksim.evaluate.test_run drive
uv run python -m hijacksim.evaluate.test_run attack
uv run python -m hijacksim.evaluate.report

# 7. post hoc analyses (after the test; read saved runs, write runs/explore/ and docs/results/)
uv run python tools/attack_outcome_audit.py
uv run python tools/monitor_safety_eval.py
uv run python tools/monitor_followup.py
uv run python tools/frame_level_departure_eval.py
uv run python tools/hparam_check.py --summary
```

Run logs go to each run folder (`build.log`, `train.log`); the console level is set with `HIJACKSIM_LOG_LEVEL`.

## Tests

```bash
uv run pytest
```

The tests cover every stage without the simulator (`tests/`); RepairBench has its own tests in `repairbench/tests/`.

## Scientific provenance

- The test protocol, checkpoints and reading rule were frozen in `configs/test_sheet.toml` before any test frame was
  recorded; the test ran once.
- The defence success rule was set before the defence models were trained.
- The departure labels in the follow-up trial were made blind and sealed before any alarm was computed.
- Analyses run after the test (learning-rate and dropout check, lap-level attack audit, monitor evaluation,
  frame-level scoring) are labelled post hoc and kept separate in `runs/explore/`.

## Design decisions

Code comments, configs, generated reports, frozen run manifests and RepairBench fixtures cite these dated decisions
(by date, from my project decision log, which is not part of this repository; the frozen records are left as written):

- **2026-11-14 (simulator spawn):** only the first connection after the simulator starts spawns the car where my
  recorded sessions start; later connections spawned it 0.5–0.9 units to the side. Every drive therefore starts a fresh
  simulator and refuses a start too far from one of my sessions. The mirror flip was removed from the recipe the same
  day (see Diagnostics).
- **2026-11-15 (architecture comparison):** G uses exactly B's data, recipe and seeds; the only change is reading the
  last 10 frames through a GRU.
- **2026-11-16 (attack design and amendment):** the pre-registered patch sizes failed offline; the amended ranges and
  the 3.0 patch are reported alongside them. Telemetry positions are the simulator's world units divided by 8 (found
  when the first camera calibration failed). Because adversarial attempts in the first design happened to start at
  speed, the main design restarts every attempt from the start line; the earlier design is reported separately.
- **2026-11-20 (defence rule, set before training):** a defence passes if its clean MAE is within +0.005 of B, it
  drives clean laps on all five training tracks, its adaptive closed-loop reset rate on generated_track is below half
  of B's, and its offline adaptive shift is below half of B's. R passed; D failed on clean laps.
- **2026-11-20 (frozen test and one approved deviation):** the test sheet was written before any test frame existed.
  On warren the sheet's start check refused every drive, because my warren recording starts 0.42 from the simulator's
  own (always identical) spawn; the warren drives were run once more with the simulator's spawn as the reference,
  nothing else changed, and mini_monaco was unaffected.

## References

- Bojarski, M., et al. (2016). End to end learning for self-driving cars. arXiv:1604.07316.
- Codevilla, F., López, A. M., Koltun, V., & Dosovitskiy, A. (2018). On offline evaluation of vision-based driving models. ECCV 2018.
- Brown, T. B., Mané, D., Roy, A., Abadi, M., & Gilmer, J. (2017). Adversarial patch. arXiv:1712.09665.
- Athalye, A., Engstrom, L., Ilyas, A., & Kwok, K. (2018). Synthesizing robust adversarial examples. ICML 2018.
- Sato, T., et al. (2021). Dirty road can attack: security of deep learning based automated lane centering under physical-world attack. USENIX Security 2021.
- Hecker, S., Dai, D., & Van Gool, L. (2018). End-to-end learning of driving models with surround-view cameras and route planners. ECCV 2018.

The full reference list is in the report.
