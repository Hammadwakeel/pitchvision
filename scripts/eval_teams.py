"""Team-assignment accuracy on the test split: colour features vs SigLIP embeddings (+UMAP), KMeans k=2 per match.

Ground truth: data/team_labels/test_team_labels.json (manual, one letter per GT player box). Each method clusters
all player crops of one match into 2 groups; accuracy is computed per match with the better of the two
cluster->kit assignments and pooled over all labelled crops. No hyper-parameter was tuned on the test split
(all settings are library defaults or fixed below before the run).

Methods
  colour_mean   : PitchVision runtime feature (torso, pitch-green masked, chroma-weighted HSV mean) + KMeans
  colour_hist   : torso HSV histogram (18 hue x 3 sat bins, green masked, L1-normalised) + KMeans
  siglip        : SigLIP ViT-B/16 image embedding of the full crop (L2-normalised) + KMeans
  siglip_umap   : as siglip, then UMAP to 3-D (n_neighbors=min(15, n-1), seed 0) + KMeans

usage: python scripts/eval_teams.py --data-root <.../data> --out results/raw/team_eval_test.json
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans

from pitchvision.teams import jersey_feature, torso_crop


def collect(root: str) -> dict[str, list[dict]]:
    crops = collections.defaultdict(list)
    for p in sorted(glob.glob(f"{root}/images/*.jpg")):
        stem = os.path.basename(p)[:-4]
        im = cv2.imread(p)
        h, w = im.shape[:2]
        for line in Path(f"{root}/labels/{stem}.txt").read_text().split("\n"):
            if not line.strip():
                continue
            c, cx, cy, bw, bh = map(float, line.split())
            if int(c) != 2:
                continue
            x1, y1 = max(int((cx - bw / 2) * w), 0), max(int((cy - bh / 2) * h), 0)
            x2, y2 = min(int((cx + bw / 2) * w), w), min(int((cy + bh / 2) * h), h)
            if x2 - x1 < 3 or y2 - y1 < 3:
                continue
            crops[stem.split("_")[0]].append({"crop": im[y1:y2, x1:x2], "box": (x1, y1, x2, y2)})
    return crops


def hist_feature(crop: np.ndarray) -> np.ndarray:
    t = torso_crop(crop, (0, 0, crop.shape[1], crop.shape[0]))
    hsv = cv2.cvtColor(t, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    mask = (~((h >= 35) & (h <= 85) & (s >= 50) & (v >= 40))).astype(np.uint8)
    hist = cv2.calcHist([hsv], [0, 1], mask, [18, 3], [0, 180, 0, 256]).ravel()
    return hist / max(hist.sum(), 1e-9)


def accuracy(pred: np.ndarray, gt: str) -> tuple[int, int]:
    kits = sorted(set(gt) - {"?"})
    idx = [i for i, g in enumerate(gt) if g != "?"]
    y = np.array([kits.index(gt[i]) for i in idx])
    p = pred[idx]
    correct = max(int((p == y).sum()), int((p == 1 - y).sum()))
    return correct, len(idx)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--labels", default="data/team_labels/test_team_labels.json")
    ap.add_argument("--model", default="google/siglip-base-patch16-224")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    import umap
    from transformers import AutoProcessor, SiglipVisionModel

    gt = {k: v for k, v in json.loads(Path(a.labels).read_text()).items() if not k.startswith("_")}
    crops = collect(os.path.join(a.data_root, "test"))
    proc = AutoProcessor.from_pretrained(a.model)
    vis = SiglipVisionModel.from_pretrained(a.model).eval()

    def km(X: np.ndarray) -> np.ndarray:
        return KMeans(2, n_init=10, random_state=0).fit_predict(X)

    tot = collections.defaultdict(lambda: [0, 0])
    per_match = {}
    t_emb = []
    for m, lst in sorted(crops.items()):
        labels = gt[m]
        assert len(labels) == len(lst), (m, len(labels), len(lst))
        feats = {}
        cm = [jersey_feature(torso_crop(c["crop"], (0, 0, c["crop"].shape[1], c["crop"].shape[0]))) for c in lst]
        cm = np.array([f if f is not None else np.zeros(3) for f in cm])  # all-green torso -> zero feature
        feats["colour_mean"] = cm
        feats["colour_hist"] = np.array([hist_feature(c["crop"]) for c in lst])
        t0 = time.perf_counter()
        with torch.no_grad():
            inp = proc(images=[cv2.cvtColor(c["crop"], cv2.COLOR_BGR2RGB) for c in lst], return_tensors="pt")
            e = vis(**inp).pooler_output.numpy()
        t_emb.append((time.perf_counter() - t0) * 1000 / len(lst))
        e = e / np.linalg.norm(e, axis=1, keepdims=True)
        feats["siglip"] = e
        feats["siglip_umap"] = umap.UMAP(n_components=3, n_neighbors=min(15, len(lst) - 1), random_state=0) \
            .fit_transform(e)
        per_match[m] = {}
        for name, X in feats.items():
            c, n = accuracy(km(X), labels)
            per_match[m][name] = round(c / n, 4)
            tot[name][0] += c
            tot[name][1] += n
        print(m, len(lst), per_match[m], flush=True)
    res = {"labels": a.labels, "model": a.model, "n_matches": len(per_match),
           "pooled_accuracy": {k: round(c / n, 4) for k, (c, n) in tot.items()},
           "n_labelled_crops": next(iter(tot.values()))[1], "per_match": per_match,
           "siglip_ms_per_crop_cpu": round(float(np.mean(t_emb)), 1)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res["pooled_accuracy"]))


if __name__ == "__main__":
    main()
