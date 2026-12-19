#!/usr/bin/env bash
# Stop a container if host MemAvailable drops below a floor (protects the shared 8 GB Jetson from OOM hangs).
# usage: scripts/mem_guard.sh <container_name> [floor_mb=900] &
set -u
NAME=$1
FLOOR=${2:-900}
while true; do
  if sudo docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    if [ "$avail" -lt "$FLOOR" ]; then
      echo "$(date -u +%FT%TZ) mem_guard: MemAvailable ${avail} MB < ${FLOOR} MB, stopping $NAME"
      sudo docker stop -t 5 "$NAME"
    fi
  fi
  sleep 1
done
