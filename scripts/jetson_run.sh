#!/usr/bin/env bash
# Run a command inside the PitchVision Jetson container with host-side tegrastats logging (UTC timestamps).
# usage: scripts/jetson_run.sh <tegrastats_log|-> <command...>
#   e.g. scripts/jetson_run.sh results/raw/tegrastats_bench.log python3 scripts/bench.py ...
# Mounts: repo -> /app, $PV_DATA (default ~/portfolio/pitchvision/datasets) -> /data,
#         $PV_RUNS (default ~/portfolio/pitchvision/runs) -> /work/runs, $PV_MEDIA -> /media_in
set -euo pipefail
IMAGE=${PV_IMAGE:-pitchvision:jetson}  # build: docker build -f docker/Dockerfile.jetson -t pitchvision:jetson .
DATA=${PV_DATA:-$HOME/portfolio/pitchvision/datasets}
RUNS=${PV_RUNS:-$HOME/portfolio/pitchvision/runs}
MEDIA=${PV_MEDIA:-$HOME/portfolio/pitchvision/media_in}
NAME=${PV_NAME:-pitchvision-job}
REPO=$(cd "$(dirname "$0")/.." && pwd)
LOG=$1; shift
mkdir -p "$RUNS" "$MEDIA"
TPID=""
if [ "$LOG" != "-" ]; then
  mkdir -p "$(dirname "$LOG")"
  TZ=UTC tegrastats --interval 500 --logfile "$LOG" &
  TPID=$!
fi
cleanup() {
  [ -n "$TPID" ] && kill "$TPID" 2>/dev/null || true
  sudo chown -R "$(id -u):$(id -g)" "$RUNS" "$REPO" 2>/dev/null || true
}
trap cleanup EXIT
sudo docker run --rm --runtime nvidia --ipc host --name "$NAME" \
  -e YOLO_CONFIG_DIR=/work/runs/.ultralytics \
  --memory "${PV_MEM:-5g}" --memory-swap "${PV_MEM:-5g}" \
  -v "$REPO":/app -v "$DATA":/data -v "$RUNS":/work/runs -v "$MEDIA":/media_in -w /app \
  --entrypoint "" "$IMAGE" "$@"
