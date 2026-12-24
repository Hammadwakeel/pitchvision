# Media sources and licences

`media/demo.mp4` and `media/demo.gif` are **modified** (annotated, scaled, concatenated) versions of the clips
below. The raw input clips are not committed.

| Segment | Source | Creator | Licence |
|---|---|---|---|
| 2 | "Aerial View of Outdoor Soccer Game", https://www.pexels.com/video/aerial-view-of-outdoor-soccer-game-29852962/ | Oscar Arce (https://www.pexels.com/@elavispon/) | Pexels License |
| 1 | "Drone View of Amateur Football Match", https://www.pexels.com/video/drone-view-of-amateur-football-match-29852984/ | Oscar Arce | Pexels License |
| 3 | "Aerial View of Football Match on Urban Field", https://www.pexels.com/video/aerial-view-of-football-match-on-urban-field-29853036/ | Oscar Arce | Pexels License |

Pexels License (https://www.pexels.com/license/, checked 2026-12-19): "All photos and videos on Pexels are free to
use", "Attribution is not required", "You can modify the photos and videos from Pexels". Not allowed: showing
identifiable people in a bad light or offensively, selling unaltered copies, implying endorsement, redistributing
on other stock platforms, use as a trademark. This repository only shows the players in a neutral analytics
overlay and does not sell or redistribute the unaltered clips. Credit to the creator is given above.

Pre-processing of the inputs (on the PC, before copying to the Jetson): 4K/30 fps originals scaled to 1920x1080,
30 fps, H.264 CRF 18 with the bundled ffmpeg (`-vf scale=1920:1080 -r 30 -c:v libx264 -crf 18 -an`).

These are amateur, small-sided matches filmed by a moving drone, i.e. **out of domain** for the detector, which
was fine-tuned on broadcast frames of professional matches (see `data/DATASET.md`).
