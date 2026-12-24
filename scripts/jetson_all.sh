#!/usr/bin/env bash
# Full measurement run on the Jetson (after training). Every number in results/summary.md comes from the files
# this script writes into results/raw/. Run from the repo root on the device:
#   scripts/jetson_all.sh [stage...]      stages: env export eval bench pipeline (default: all)
# Requires: image pitchvision:jetson (docker build -f docker/Dockerfile.jetson -t pitchvision:jetson .),
#           datasets in $PV_DATA, run dir $PV_RUNS with y11s_1280/weights/best.pt, clips in $PV_MEDIA.
set -euo pipefail
cd "$(dirname "$0")/.."
RAW=results/raw
RUN=/work/runs/${PV_MODEL_RUN:-y11s_1280}
W=$RUN/weights
DATA=/data/fpd/data/data.yaml
IMGSZ=${PV_IMGSZ:-1280}
BENCH_CLIP=/media_in/pexels_29852984.mp4
STAGES=${*:-env export eval bench pipeline}
mkdir -p "$RAW"

guard() {  # memory guard for the named container (stops it if MemAvailable < 900 MB)
  scripts/mem_guard.sh "$1" 900 >> "$RAW/mem_guard.log" 2>&1 &
  GUARD_PID=$!
}
unguard() { kill "${GUARD_PID:-0}" 2>/dev/null || true; }
job() {  # job <name> <tegrastats-log|-> <cmd...>
  local name=$1; shift
  guard "pv-$name"
  PV_NAME="pv-$name" scripts/jetson_run.sh "$@"
  unguard
}

for st in $STAGES; do
  case $st in
  env)
    {
      echo "date_utc: $(date -u +%FT%TZ)"
      echo "host: $(hostname)  (Jetson Orin Nano 8GB devkit)"
      echo "l4t: $(head -1 /etc/nv_tegra_release)"
      echo "nvpmodel: $(sudo nvpmodel -q 2>/dev/null | tr '\n' ' ')"
      echo "jetson_clocks: not enabled (default DVFS)"
      echo "image: $(sudo docker image inspect pitchvision:jetson --format '{{.Id}}' 2>/dev/null) (FROM ultralytics/ultralytics:8.3.51-jetson-jetpack6)"
      sudo docker run --rm --runtime nvidia --entrypoint "" pitchvision:jetson python3 -c \
        "import torch,tensorrt,ultralytics,cv2;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'| tensorrt',tensorrt.__version__,'| ultralytics',ultralytics.__version__,'| opencv',cv2.__version__)" 2>/dev/null| tail -1
      free -m | head -2
    } > "$RAW/env.txt"
    cat "$RAW/env.txt" ;;
  export)
    job export - python3 scripts/export_engines.py --weights "$W/best.pt" --data "$DATA" --imgsz "$IMGSZ" --modes ${PV_EXPORT_MODES:-fp16 int8} \
      2>&1 | tee "$RAW/export.log" ;;
  eval)
    job eval - python3 scripts/evaluate.py --data "$DATA" --imgsz "$IMGSZ" --out "$RAW/eval_test.json" \
      --weights "$W/best.pt" "$W/best_fp16.engine" "$W/best_int8.engine" 2>&1 | tee "$RAW/eval.log" ;;
  bench)
    TZ=UTC tegrastats --interval 500 --logfile "$RAW/tegrastats_bench.log" & TP=$!
    for e in "best.pt:pytorch_fp16:--half" "best_fp16.engine:trt_fp16:" "best_int8.engine:trt_int8:"; do
      IFS=: read -r f lab flag <<< "$e"
      job "bench-$lab" - python3 scripts/bench.py --weights "$W/$f" --video "$BENCH_CLIP" --imgsz "$IMGSZ" \
        --frames 300 --warmup 30 $flag --label "$lab" --out "$RAW/bench_$lab.json" 2>&1 | tail -3
      sleep 10  # idle gap between engines in the power log
    done
    kill $TP ;;
  pipeline)
    for id in 29852962 29852984 29853036; do
      job "run-$id" "$RAW/tegrastats_pipeline_trt_fp16_$id.log" pitchvision run --config "configs/demo_$id.yaml" \
        --set output.dir=/work/runs/out/demo_$id 2>&1 | tee "$RAW/run_trt_fp16_$id.log" | tail -2
      mkdir -p "$RAW/pipeline_trt_fp16_$id"
      cp "${PV_RUNS:-$HOME/portfolio/pitchvision/runs}/out/demo_$id/summary.json" "$RAW/pipeline_trt_fp16_$id/"
      mv "$RAW/tegrastats_pipeline_trt_fp16_$id.log" "$RAW/pipeline_trt_fp16_$id/tegrastats.log"
    done
    # same segment with the other engines (end-to-end comparison, no video writing differences)
    for e in "best.pt:pytorch_fp16" "best_int8.engine:trt_int8"; do
      IFS=: read -r f lab <<< "$e"
      job "run-$lab" "$RAW/tegrastats_pipeline_$lab.log" pitchvision run --config configs/demo_29852984.yaml \
        --set detector.weights="$W/$f" output.dir=/work/runs/out/cmp_$lab 2>&1 | tee "$RAW/run_$lab.log" | tail -2
      mkdir -p "$RAW/pipeline_${lab}_29852984"
      cp "${PV_RUNS:-$HOME/portfolio/pitchvision/runs}/out/cmp_$lab/summary.json" "$RAW/pipeline_${lab}_29852984/"
      mv "$RAW/tegrastats_pipeline_$lab.log" "$RAW/pipeline_${lab}_29852984/tegrastats.log"
    done ;;
  *) echo "unknown stage $st"; exit 1 ;;
  esac
done
