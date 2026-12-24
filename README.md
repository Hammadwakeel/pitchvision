# PitchVision: football analytics on NVIDIA Jetson Orin Nano

PitchVision turns a single fixed or drone camera over a football pitch into **match data on the device**:
it detects players, goalkeepers, referees and the ball (a YOLO11s fine-tune). It tracks people with ByteTrack
and assigns teams by unsupervised clustering of kit colour, with referees and goalkeepers kept out of the team
vote. A pitch homography gives a top-down radar view, per-player distance and speed, ball possession with
hysteresis, team possession % and heatmaps. Outputs are an annotated video with HUD and radar, CSV/JSON files,
and a small web dashboard. Everything runs in one Docker container on an 8 GB Jetson Orin Nano. No video leaves
the box.

![demo](media/demo.gif)

Full demo (40 s, real Jetson output, three licensed Pexels drone clips): [`media/demo.mp4`](media/demo.mp4)

**Measured results:**

- **Detection** (held-out test split, 25 images, YOLO11s @1280, TensorRT FP16 on the Jetson): mAP50-95 0.689 overall
  and **0.335 for the ball** (ball recall 0.47). The ball is the hard class.
- **Tiled ball pass:** a 2x2 tiled ball pass, chosen on validation, raises ball AP50 on test from 0.612 to 0.684 and
  max recall from 0.667 to 0.833. AP50-95 drops (0.299 to 0.269), and the pass costs extra compute.
- **INT8 is not usable for the ball:** test ball mAP50 falls from 0.635 to 0.394, with recall 0.0 at the operating
  threshold.
- **Team assignment** (488 hand-labelled test crops, 9 matches): the colour feature reaches **96.9 %** accuracy,
  against 93.2 % for a colour histogram, 56.4 % for SigLIP embeddings and 84.0 % for SigLIP + UMAP.
- **Pitch keypoints:** a YOLO11s-pose pitch keypoint model reaches keypoint mAP50 0.773 on test, but its
  homography is off by a median of **3.1 m**. Manual keypoints with optical-flow tracking are used instead
  (see the negative result below).
- **Throughput:** the full pipeline runs at **5.6-5.9 FPS on 1080p with TRT FP16** (7.1 FPS with INT8) at 6.7 W
  board power, in 15 W mode. The detector alone runs at 16.1 FPS.

Full tables: [`results/summary.md`](results/summary.md).

## Who it is for

- **Amateur and youth clubs, academies, futsal / 5-a-side venues** that record matches with a phone or drone
  and want distance, speed, possession and heatmaps without a cloud subscription or a GPU server.
- **Venue operators and small broadcasters** who need an overlay (radar, possession bar) rendered on cheap
  edge hardware next to the camera.
- **Scouting / performance analysts** who want a self-hosted, inspectable pipeline whose error sources are
  documented, rather than a black-box number.

## Architecture

```mermaid
flowchart LR
  S[VideoSource<br/>file / RTSP] --> D[Detector<br/>YOLO11s TRT FP16 @1280<br/>+ optional 2x2 ball tiles]
  D -->|players, GK, referees| F[On-pitch filter<br/>foot point inside pitch]
  F --> T[ByteTrack]
  D -->|ball| B[BallTracker<br/>gated CV model<br/>+ gap interpolation]
  S --> C[CameraMotion<br/>LK flow on pitch ROI,<br/>players masked]
  K[YAML keypoints / keyframes<br/>or pitch keypoint model] --> H[Homography<br/>image -> pitch metres]
  C --> H
  T --> TM[Teams<br/>torso colour k-means,<br/>3-cluster guard, voting]
  T --> H
  B --> P[Possession<br/>nearest player + hysteresis]
  H --> P
  H --> ST[Distance / speed<br/>smoothing + outlier rejection]
  TM --> P
  P --> O[Outputs]
  ST --> O
  H --> R[Radar minimap + heatmaps]
  R --> O
  O --> V[annotated.mp4 + HUD]
  O --> X[tracks.csv, ball.csv, summary.json]
  O --> W[FastAPI dashboard]
```

| Module | What it does |
|---|---|
| `pitchvision/detector.py` | Ultralytics YOLO (`.pt` or TensorRT `.engine`). The ball uses a lower confidence threshold, and an optional RxC tiled pass for the ball is merged with NMS. |
| `pitchvision/tracking.py` | ByteTrack (Ultralytics implementation) on players, goalkeepers and referees. |
| `pitchvision/ball.py` | Single-ball tracker with a gated constant-velocity prediction. Offline linear interpolation fills gaps of up to `max_gap` frames. |
| `pitchvision/teams.py` | Torso crop with the pitch-green mask removed, then a mean chroma/value feature. k-means is fitted with k=2, or k=3 when a small third cluster (a goalkeeper or referee kit) appears. Per-track majority vote. |
| `pitchvision/homography.py` | Homography from keypoints (RANSAC), reprojection error in metres, and camera-motion compensation by Lucas-Kanade flow inside the pitch polygon. Manual keyframe re-calibration. |
| `pitchvision/pitch_keypoints.py` | 32-point standard pitch model and per-frame homography from a YOLO11 pose model. |
| `pitchvision/possession.py`, `stats.py` | Possession with hysteresis (team %, contested frames). Distance and speed with smoothing and rejection of physically impossible steps. |
| `pitchvision/minimap.py`, `annotate.py` | Radar view, heatmaps, ellipses/IDs, HUD. |
| `pitchvision/api/` | FastAPI single-page dashboard (`pitchvision serve`). |

![dashboard](media/dashboard.png)

## Quick start (Jetson, JetPack 6.0)

```bash
git clone <this repo> pitchvision && cd pitchvision
docker build -f docker/Dockerfile.jetson -t pitchvision:jetson .        # FROM ultralytics 8.3.51-jetson-jetpack6
# dataset (CC BY 4.0, see data/DATASET.md) -> ~/portfolio/pitchvision/datasets/fpd/data
PV_NAME=pv-train scripts/jetson_run.sh - python3 scripts/train.py --model yolo11s.pt \
    --data /data/fpd/data/data.yaml --imgsz 1280 --batch 2 --workers 1 --epochs 100 --name y11s_1280
PV_EXPORT_MODES="fp16" scripts/jetson_all.sh export        # TensorRT engine
scripts/jetson_all.sh eval bench pipeline                  # the measurements in results/
docker compose --profile run run --rm pitchvision run --config configs/demo_29852984.yaml
docker compose up dashboard                                # http://<jetson-ip>:8080
```

`scripts/jetson_run.sh` starts every container with `--memory 5g --memory-swap 5g` and logs `tegrastats` on the
host. `scripts/mem_guard.sh` stops the container if MemAvailable falls below 900 MB, so a job can never take
down the 8 GB board.

CLI (inside the container or any Python >= 3.10 env with `pip install -e .[detect,api]`):

```bash
pitchvision run   --config configs/demo_29852984.yaml --set detector.ball_tiles=2x2
pitchvision serve --results out/demo_29852984 --port 8080
python scripts/keypoint_tool.py grid  ...     # grid overlay to read pitch keypoints off a frame
python scripts/keypoint_tool.py check ...     # overlay the projected pitch lines of a keypoint YAML
```

### Calibrating a new camera

Write a YAML with at least four image points and their pitch coordinates in metres
(`configs/keypoints_example.yaml`). Non-standard pitches can declare their own `markings`. Use
`keypoint_tool.py check` to overlay the projected lines. For a moving camera, set `pitch.camera_motion: true`.
Flow is then tracked inside the pitch polygon (or a `flow_roi_rect_m`) with players masked out. When drift
builds up, add `keyframes:` (frame index and keypoints) to re-anchor. For broadcast views of standard
pitches, `pitchvision/pitch_keypoints.py` estimates the homography per frame from a pose model instead.

## Results

All Jetson numbers come from a Jetson Orin Nano 8 GB devkit with L4T R36.3, `nvpmodel` **15W** and
`jetson_clocks` off. The software was the `ultralytics/ultralytics:8.3.51-jetson-jetpack6` image (torch 2.3.0,
TensorRT 8.6.2). Raw logs are in [`results/raw/`](results/raw/), and
[`results/summary.md`](results/summary.md) is generated from them by `scripts/make_summary.py`.

### Evaluation protocol

- **Detector:** YOLO11s fine-tuned at 1280 px for 100 epochs (seed 0) on *football-players-detection*
  (CC BY 4.0, 298 train / 49 valid / 25 test images). Every selection (epoch, tiling configuration) was made on
  **valid**, and **test** was run once per configuration.
- **Team assignment:** the colour feature was designed on the demo clips. On the test split, every ground-truth
  player box (499 crops, 488 unambiguous) was hand-labelled by kit. Each method clusters each match with k=2, and
  accuracy is permutation-invariant.
- **Tracking (HOTA/IDF1): not measured.** The dataset has no identities, and no football clip with tracking
  ground truth under a redistributable licence was used (SoccerNet-Tracking needs an NDA).

### Detection, held-out test split (25 images; 24 balls, 19 GK, 500 players, 56 referees)

| Engine | ball P | ball R | ball mAP50 | ball mAP50-95 | GK mAP50-95 | player mAP50-95 | referee mAP50-95 | all mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | 0.856 | 0.496 | 0.635 | 0.322 | 0.813 | 0.872 | 0.769 | 0.694 |
| TensorRT FP16 | 1.000 | 0.466 | 0.635 | 0.335 | 0.805 | 0.855 | 0.761 | 0.689 |
| TensorRT INT8 | 1.000 | 0.000 | 0.394 | 0.187 | 0.694 | 0.761 | 0.518 | 0.540 |

Ultralytics `model.val(split='test', batch=1, imgsz=1280)` on the Jetson. INT8 was calibrated on the
valid split (49 images). It costs 15 mAP50-95 points overall and destroys ball recall, so FP16 is the
deployment engine.

### Ablations

**Small-ball handling: tiled ball pass** (PyTorch FP32, own COCO-style AP, `scripts/eval_ball_tiling.py`)

| Config | valid AP50 | valid AP50-95 | valid max recall | test AP50 | test AP50-95 | test max recall |
|---|---:|---:|---:|---:|---:|---:|
| full frame only @1280 | 0.578 | 0.296 | 0.622 | 0.612 | 0.299 | 0.667 |
| + 2x2 tiles @960 | 0.659 | 0.331 | 0.733 | - | - | - |
| + 3x3 tiles @960 | 0.724 | 0.314 | 0.844 | - | - | - |
| **+ 2x2 tiles @1280** (chosen on valid) | **0.750** | **0.350** | **0.889** | **0.684** | 0.269 | **0.833** |

On test, tiling finds more balls (recall +0.17, AP50 +0.07), but the boxes are less tight (AP50-95 -0.03). The
test set has 24 balls, so a difference of one or two balls moves these numbers. The tiled pass runs the
detector four more times per frame. It is off in the demo configurations and enabled with
`--set detector.ball_tiles=2x2`. Its Jetson latency was not measured.

**Team assignment features** (test split, 488 labelled crops, `scripts/eval_teams.py`)

| Feature | pooled accuracy | worst match |
|---|---:|---:|
| **Torso colour mean (chroma + value, green masked), used in the pipeline** | **0.969** | 0.800 |
| HSV colour histogram (18 hue x 3 sat bins, torso, green masked) | 0.932 | 0.564 |
| SigLIP base-224 image embedding + KMeans | 0.564 | 0.500 |
| SigLIP + UMAP(3) + KMeans | 0.840 | 0.518 |

The embedding approach (SigLIP + UMAP + KMeans) beats raw SigLIP clearly but loses to the hand-built colour
feature. Two findings:

- On these broadcast frames, the main thing that separates two teams is kit colour. Generic embeddings also
  encode pose, scale and background.
- SigLIP costs 704 ms per crop on the PC CPU. It would need its own TensorRT engine on the Jetson.

The comparison was run once on test, after the colour feature had been designed on other footage.

**Engine precision** (Jetson, 1080p video frames, batch 1, `scripts/bench.py`, 300 frames)

| Engine | wall p50 ms | wall p95 ms | FPS | inference p50 ms | board power W | test mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch FP16 | 60.9 | 65.6 | 16.4 | 38.3 | 10.10 | (FP32: 0.694) |
| TensorRT FP16 | 61.8 | 71.7 | 16.1 | 34.2 | 8.61 | 0.689 |
| TensorRT INT8 | 57.3 | 59.4 | 17.9 | 29.1 | 6.01 | 0.540 |

The wall time covers the whole `predict()` call. At 1280 px it is dominated by CPU pre-processing of the
1080p frame (about 24 ms of the 62 ms for FP16), so TensorRT shortens the network time but not the wall time.
Power is the mean `tegrastats` VDD_IN (whole board) over the timed window.

**Camera motion** (drone clips): LK flow restricted to the pitch, with players masked, keeps the radar
aligned on the oblique clip; the remaining drift was small by visual check, and there were 0 flow failures.
On the orbiting clip, flow alone drifted (fence parallax), so two manual keyframes (frames 120 and 240)
re-anchor it. About 1 m of drift is visible at the end of that segment. These checks are visual only; the
clips have no ground truth.

**Pitch keypoint model: a negative result** (YOLO11s-pose @640 trained on worker7 for 100 epochs, 32 pitch
keypoints, CC BY 4.0 dataset with 255 / 34 / 28 images; `scripts/eval_pitch.py`)

| Split | keypoint mAP50 | keypoint mAP50-95 | homography error, median m | mean m | p95 m | images with median < 2 m | GT-keypoint fit, median m |
|---|---:|---:|---:|---:|---:|---:|---:|
| valid (34) | 0.972 | 0.567 | 2.82 | 19.7 | 63.7 | 9 / 34 | 0.45 |
| test (28) | 0.773 | 0.439 | 3.07 | 37.1 | 135.7 | 4 / 28 | 0.52 |

Method: a homography is fitted from the predicted keypoints and applied to the ground-truth keypoints, and the
error is the distance to their model positions in metres. The confidence threshold (0.5) and the RANSAC inlier
threshold (10 m) were chosen on valid by median error, out of conf {0.5, 0.8} x RANSAC {LSQ, 1, 3, 5, 10} m.
The "GT-keypoint fit" column fits the homography to the labels themselves; it is the floor set by the
120 x 70 m model and the labelling.

The detection-style metric looks good, but the metric homography is not: a median error of about 3 m, with
heavy tails. At 640 px input, keypoint localisation error (about 40 px in the 1920 px frames we inspected) turns
into metres far from the camera. Some images also flip left and right halves. **The pipeline therefore uses
manual keypoints plus flow tracking (the results above), not this model.** `pitchvision/pitch_keypoints.py`
stays as an option for broadcast views. A higher-resolution keypoint model and temporal smoothing are the
obvious next steps; neither was tried. The model is also for standard pitches only and does not apply to the
small-sided demo pitches.

### End-to-end pipeline on the Jetson (1080p30 input, annotated 1080p video written)

| Clip | engine | frames | FPS | frame p50 ms | frame p95 ms | detect p50 | track p50 | analytics p50 | render+write p50 | board W |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| oblique (29852984) | PyTorch FP16 | 382 | 5.0 | 183.3 | 191.3 | 103.1 | 3.2 | 25.6 | 50.9 | 6.67 |
| oblique (29852984) | **TRT FP16** | 382 | **5.6** | 163.7 | 174.1 | 85.8 | 3.2 | 24.4 | 51.0 | 6.68 |
| oblique (29852984) | TRT INT8 | 382 | 7.1 | 123.9 | 131.1 | 54.0 | 2.1 | 18.1 | 49.8 | 5.99 |
| orbiting (29852962) | TRT FP16 | 454 | 5.7 | 163.3 | 174.2 | 84.9 | 3.4 | 22.3 | 52.9 | 6.72 |
| top-down (29853036) | TRT FP16 | 368 | 5.9 | 154.8 | 163.7 | 84.8 | 2.4 | 23.4 | 44.6 | 6.78 |

The pipeline is sequential (detect, then track, then analytics, then render). The detect step (85 ms p50)
is slower than the stand-alone detector benchmark (62 ms). One cause is the lower confidence threshold that
lets ball candidates through, but the gap was not profiled further. Analytics includes LK camera-motion
estimation. Rendering and 1080p `mp4v` encoding take about 50 ms on the CPU. The pipeline does not reach the
camera's 30 FPS. It suits post-match processing on the device, or live use at a reduced frame rate.

## Limitations

- **Domain shift.** The detector was trained on broadcast-angle professional footage. On the top-down drone
  clip it finds only 4 of the roughly 12 players in a sample frame at 1280 px (9 with 2x2 tiles, checked on
  that single frame). As a result, team totals and possession on that clip are not meaningful. The oblique
  clips work better but still miss players behind the fence. The demo shows these failures rather than hiding
  them.
- **Small test set.** There are 25 test images and 24 test balls, and frames from the same matches appear in
  every split (the split is per frame, not per match). The test numbers are therefore optimistic for unseen
  stadiums.
- **Distances are only as good as the homography.** The demo pitches are small-sided pitches of unknown size.
  Their dimensions were *assumed* (a 57 x 20 m model anchored on an approximately 5 m goal), so absolute
  distances and speeds carry an unquantified scale error on top of the keypoint fit (RMS 0.05-0.13 m at the
  calibration frames). Camera-motion drift adds error as the clip goes on. Per-player speed is smoothed and
  steps faster than 11 m/s are rejected; the number of rejected steps is reported in `summary.json`.
- **Possession** is "nearest player within 2 m, held for 6 frames". It knows nothing about ball height,
  passes in flight or occlusion. When the ball is lost, the frame counts for the last owner and is also
  reported as contested.
- **Team clustering** assumes two outfield kits that differ in colour or brightness. Clashing kits, or kits the
  same colour as the pitch, will fail. Goalkeepers are assigned to a team by side of the pitch.
- **Not measured:** HOTA/IDF1 (no licensed tracking ground truth), Jetson latency of the tiled ball pass, and
  headless throughput.
- **Not real-time at 30 FPS.** The pipeline reaches 5.6 FPS with FP16.

## Tests and CI

`pytest` runs 35 CPU-only tests:

- homography recovery and reprojection error;
- the 32-point pitch model (mirror symmetry against the dataset `flip_idx`, RANSAC that ignores low-confidence
  keypoints);
- team clustering (two kits, a striped kit, a goalkeeper third cluster, voting, side assignment);
- possession hysteresis, distance/speed with outlier rejection, ball gap interpolation and NMS;
- an end-to-end pipeline run on a synthetic clip with a scripted detector, plus the REST API.

GitHub Actions runs `ruff` and `pytest` on Python 3.10 and 3.12.

```bash
pip install -e ".[dev]" && ruff check . && pytest -q
```

## Repository layout

```
pitchvision/      package (detector, tracking, teams, homography, pitch_keypoints, ball, possession, stats,
                  minimap, annotate, pipeline, cli, api/)
configs/          demo and example configs, per-clip keypoint YAMLs
scripts/          train, export_engines, evaluate, bench, eval_ball_tiling, eval_teams, eval_pitch,
                  make_summary, make_demo, keypoint_tool, jetson_run.sh, jetson_all.sh, mem_guard.sh
data/             DATASET.md, pitch.yaml, team_labels/ (hand labels for the team evaluation)
results/          raw logs and JSON (results/raw), generated summary.md
media/            demo.mp4, demo.gif, dashboard.png, SOURCES.md
docker/           Dockerfile.jetson (pinned)
tests/            CPU unit and integration tests
```

## Licences

- PitchVision source code: MIT ([`LICENSE`](LICENSE)).
- **Ultralytics YOLO11 (weights and the `ultralytics` package) is AGPL-3.0.** The Docker image, and any
  deployment that bundles Ultralytics, falls under AGPL-3.0 unless you hold an Ultralytics Enterprise licence.
  The detector sits behind a small interface (`pitchvision/detector.py`), so it can be swapped out.
- Datasets: *football-players-detection* and the football pitch keypoint dataset, both **CC BY 4.0** (Roboflow
  Universe). Attribution and URLs are in [`data/DATASET.md`](data/DATASET.md). Images are not committed.
  SoccerNet was not used: it requires an NDA, which is incompatible with a public repo.
- SigLIP (`google/siglip-base-patch16-224`, used only in the team-feature evaluation): Apache-2.0.
- Demo footage: three clips by Oscar Arce on Pexels, under the Pexels License. They were modified (annotated
  and scaled). Details are in [`media/SOURCES.md`](media/SOURCES.md).
- NVIDIA base image and JetPack components: NVIDIA licence terms.
