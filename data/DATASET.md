# Dataset

Images and labels are **not** committed. This file records where the data comes from, its licence and the
exact splits used.

| Field | Value |
|---|---|
| Name | football-players-detection, version 1 (Roboflow export 2025-10-28) |
| Origin | Roboflow Universe, workspace `football-project-pifbc`, project `football-players-detection-3zvbc-yyhdl` |
| Origin URL | https://universe.roboflow.com/football-project-pifbc/football-players-detection-3zvbc-yyhdl/dataset/1 |
| Mirror used for download | https://huggingface.co/datasets/martinjolif/football-player-detection (dataset card: `license: cc-by-4.0`) |
| Licence | **CC BY 4.0** (as stated in the export's `README.dataset.txt` and `data.yaml`: "License: CC BY 4.0") |
| Format | YOLO (normalised `cls cx cy w h`), images 1920x1080 JPEG |
| Classes | 0 `ball`, 1 `goalkeeper`, 2 `player`, 3 `referee` |
| Pre-processing / augmentation in the export | none ("No image augmentation techniques were applied") |

## Splits (used as provided, no re-shuffling)

| Split | Images | ball | goalkeeper | player | referee |
|---|---:|---:|---:|---:|---:|
| train | 298 | 258 | 230 | 5955 | 690 |
| valid | 49 | 45 | 39 | 973 | 117 |
| test (held out, used only for final metrics) | 25 | 24 | 19 | 500 | 56 |

Counts are label instances, computed from the label files on the training device
(`collections.Counter` over the first column of every label file).

Notes and caveats:

* The **test split is small** (25 images, 24 ball instances), so per-class test metrics have wide confidence
  intervals; the ball AP in particular can move by several points with one or two detections.
* The frames are broadcast-style wide shots of professional matches (file names suggest they were sampled
  from the public DFL Bundesliga Data Shootout clips). Images from the same match/clip appear in more than one
  split (the provided split is per-frame, not per-match), so test scores measure in-domain generalisation, not
  generalisation to new stadiums or camera set-ups.
* INT8 TensorRT calibration uses the **valid** split only.

## Attribution (CC BY 4.0)

"football-players-detection Dataset", Football project, Roboflow Universe, 2025,
https://universe.roboflow.com/football-project-pifbc/football-players-detection-3zvbc-yyhdl, licensed under
CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The fine-tuned weights produced by this repository
are a derivative work and are shared under the same attribution requirement; see the README for the
Ultralytics AGPL-3.0 terms that also apply to the weights and training code.

## Download

```bash
# on the training device (no token needed for this public dataset)
pip install -U "huggingface_hub[cli]"
hf download martinjolif/football-player-detection --repo-type dataset --local-dir datasets/fpd
# -> datasets/fpd/data/{train,valid,test}/{images,labels}, datasets/fpd/data/data.yaml
```

## Pitch keypoint dataset (pose model)

- **Football pitch keypoints**, Hugging Face dataset https://huggingface.co/datasets/martinjolif/football-pitch-detection
  (from Roboflow Universe, https://universe.roboflow.com/football-project-pifbc/football-field-detection-f07vi-d0ele, per the dataset card); licence **CC BY 4.0**.
- 32 pitch keypoints per image (corner flags, penalty/goal-area corners, penalty spots, halfway line, centre circle),
  splits used as provided: train 255 / valid 34 / test 28 images. Broadcast-view standard pitches (120 x 70 m
  model in `pitchvision/pitch_keypoints.py`).
- Downloaded on the training Jetson into `datasets/pitch/data`; `data/pitch.yaml` gives `kpt_shape: [32, 3]` and
  the dataset's `flip_idx`. Images are not committed.
