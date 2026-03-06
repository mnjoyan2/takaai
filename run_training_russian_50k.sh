#!/bin/bash
set -e

cd /root/inworld-tts

if [ -f wandb.env ]; then
    source wandb.env
fi

LOG_FILE="${TRAINING_LOG_FILE:-/root/inworld-tts/training_russian_50k.log}"
EXPERIMENT_NAME="${TRAINING_RUN_NAME:-russian_50k_20260302_185748}"

export TRAINING_LOG_FILE="$LOG_FILE"
export TRAINING_MAX_STEPS="50000"

echo "Starting training dashboard on http://0.0.0.0:8765"
echo "Log file: $LOG_FILE"
echo ""

/venv/main/bin/python tools/monitoring/training_dashboard.py &
DASHBOARD_PID=$!

sleep 2

echo "Starting training (output to $LOG_FILE). Survives SSH disconnect (nohup)."
export PYTHONUNBUFFERED=1
nohup env TRAINING_LOG_FILE="$LOG_FILE" TRAINING_MAX_STEPS="${TRAINING_MAX_STEPS:-50000}" PYTHONUNBUFFERED=1 LOG_FILE="$LOG_FILE" EXPERIMENT_NAME="$EXPERIMENT_NAME" bash -c '
  cd /root/inworld-tts
  /venv/main/bin/python -u tts/training/main.py \
    --config_path=configs/russian_50k_sft.json \
    --experiment_dir=./experiments \
    --run_name="$EXPERIMENT_NAME" \
    --use_wandb \
    --project_name=inworld-tts-russian \
    2>&1 | tee "$LOG_FILE"
' &
TRAIN_PID=$!
wait $TRAIN_PID
kill $DASHBOARD_PID 2>/dev/null || true
