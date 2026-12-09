#!/bin/bash
# Core scoring run. Resumable, restarts on failure, keeps the Mac awake (needs AC power).
#   PAIR=primary bash scripts/run_all.sh
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for attempt in 1 2 3 4 5 6; do
  caffeinate -dims .venv/bin/python -I scripts/score.py \
    --datasets raid_human liang raid_ai persuade --pair "${PAIR:-primary}" && exit 0
  echo "$(date) attempt $attempt failed, restarting in 60 s"
  sleep 60
done
exit 1
