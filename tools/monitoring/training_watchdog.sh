#!/bin/bash
#
# Training watchdog: monitors the training process and auto-restarts on crash.
# Finds the latest checkpoint automatically and resumes from it.
#
# Usage: nohup bash tools/monitoring/training_watchdog.sh > watchdog.log 2>&1 &
#

set -o pipefail

WORK_DIR="/root/inworld-tts"
CONFIG_PATH="configs/russian_50k_full_sft.json"
EXPERIMENT_DIR="./experiments"
RUN_NAME="russian_50k_full_sft"
LOG_FILE="/root/inworld-tts/training_russian_50k.log"
WATCHDOG_LOG="/root/inworld-tts/watchdog.log"
MAX_RESTARTS=10
RESTART_DELAY=30
HEALTH_CHECK_INTERVAL=60
LEARNING_CHECK_INTERVAL=300
QUALITY_GATE_STEPS="3000 5000 10000"
QUALITY_GATE_DONE=""

cd "$WORK_DIR"

if [ -f wandb.env ]; then
    source wandb.env
fi

restart_count=0

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] WATCHDOG: $1" | tee -a "$WATCHDOG_LOG"
}

find_latest_checkpoint() {
    local exp_dir="$WORK_DIR/experiments/$RUN_NAME"
    ls -t "$exp_dir"/checkpoint_*.pt 2>/dev/null | head -1
}

get_checkpoint_step() {
    local ckpt_path="$1"
    basename "$ckpt_path" | sed 's/checkpoint_//;s/\.pt//'
}

update_config_checkpoint() {
    local ckpt_path="$1"
    local tmp_config=$(mktemp)
    /venv/main/bin/python -c "
import json, sys
with open('$CONFIG_PATH') as f:
    cfg = json.load(f)
cfg['checkpointing']['checkpoint_file_to_resume_from'] = '$ckpt_path'
with open('$tmp_config', 'w') as f:
    json.dump(cfg, f, indent=4)
print('Config updated with checkpoint: $ckpt_path')
"
    mv "$tmp_config" "$CONFIG_PATH"
}

clear_config_checkpoint() {
    local tmp_config=$(mktemp)
    /venv/main/bin/python -c "
import json
with open('$CONFIG_PATH') as f:
    cfg = json.load(f)
cfg['checkpointing'].pop('checkpoint_file_to_resume_from', None)
with open('$tmp_config', 'w') as f:
    json.dump(cfg, f, indent=4)
"
    mv "$tmp_config" "$CONFIG_PATH"
}

start_training() {
    local ckpt_path="$1"

    if [ -n "$ckpt_path" ]; then
        local step=$(get_checkpoint_step "$ckpt_path")
        log "Resuming training from checkpoint step $step: $ckpt_path"
        update_config_checkpoint "$ckpt_path"
    else
        log "Starting fresh training (no checkpoint)"
        clear_config_checkpoint
    fi

    export PYTHONUNBUFFERED=1
    /venv/main/bin/python -u tts/training/main.py \
        --config_path="$CONFIG_PATH" \
        --experiment_dir="$EXPERIMENT_DIR" \
        --run_name="$RUN_NAME" \
        --use_wandb \
        --project_name=inworld-tts-russian \
        2>&1 | tee -a "$LOG_FILE" &

    _STARTED_PID=$!
    log "Training started with PID: $_STARTED_PID"
}

run_quality_gate_if_needed() {
    local current_step
    current_step=$(grep "Training step" "$LOG_FILE" | tail -1 | grep -oP 'step \K[0-9]+' || echo "0")

    for gate_step in $QUALITY_GATE_STEPS; do
        if [ "$current_step" -ge "$gate_step" ] && ! echo "$QUALITY_GATE_DONE" | grep -q "$gate_step"; then
            QUALITY_GATE_DONE="$QUALITY_GATE_DONE $gate_step"

            local exp_dir="$WORK_DIR/experiments/$RUN_NAME"
            local nearest_ckpt=""
            for ckpt in "$exp_dir"/checkpoint_*.pt; do
                [ -f "$ckpt" ] && nearest_ckpt="$ckpt"
            done

            if [ -z "$nearest_ckpt" ]; then
                log "QUALITY GATE step $gate_step: No checkpoint found, skipping"
                return
            fi

            log "QUALITY GATE step $gate_step: Testing checkpoint $nearest_ckpt..."

            local qg_output
            qg_output=$(/venv/main/bin/python tools/monitoring/quality_gate.py "$nearest_ckpt" 2>&1)
            local qg_exit=$?

            local result_line
            result_line=$(echo "$qg_output" | grep "QUALITY GATE:" | tail -1)
            local expected_line
            expected_line=$(echo "$qg_output" | grep "Expected:" | head -1)
            local transcribed_line
            transcribed_line=$(echo "$qg_output" | grep "Transcribed:" | head -1)

            if [ "$qg_exit" -eq 0 ]; then
                log "QUALITY GATE step $gate_step: PASS - $result_line"
            elif [ "$qg_exit" -eq 1 ]; then
                log "QUALITY GATE step $gate_step: WARN - $result_line"
            else
                log "QUALITY GATE step $gate_step: FAIL - $result_line"
                log "  $expected_line"
                log "  $transcribed_line"
                log "  Model is not learning text-to-speech correctly."
            fi
        fi
    done
}

check_learning_health() {
    local output
    output=$(/venv/main/bin/python tools/monitoring/health_check.py "$LOG_FILE" 2>&1)
    local exit_code=$?

    if [ "$exit_code" -eq 2 ]; then
        log "LEARNING HEALTH - CRITICAL ISSUES DETECTED:"
        while IFS= read -r line; do
            log "  $line"
        done <<< "$output"
    elif [ "$exit_code" -eq 1 ]; then
        log "LEARNING HEALTH - WARNINGS:"
        echo "$output" | grep -E "WARNING|OK:" | while IFS= read -r line; do
            log "  $line"
        done
    else
        local step_info
        step_info=$(echo "$output" | grep "Training at step" | head -1)
        log "LEARNING HEALTH - OK: $step_info"
    fi
}

monitor_process() {
    local pid="$1"
    local checks_since_learning=0

    while kill -0 "$pid" 2>/dev/null; do
        sleep "$HEALTH_CHECK_INTERVAL"

        if ! kill -0 "$pid" 2>/dev/null; then
            break
        fi

        local last_log_time=$(stat -c %Y "$LOG_FILE" 2>/dev/null || echo 0)
        local now=$(date +%s)
        local stale_seconds=$((now - last_log_time))

        if [ "$stale_seconds" -gt 1800 ]; then
            log "WARNING: Log file hasn't been updated for ${stale_seconds}s. Training may be stuck."
        fi

        checks_since_learning=$((checks_since_learning + HEALTH_CHECK_INTERVAL))
        if [ "$checks_since_learning" -ge "$LEARNING_CHECK_INTERVAL" ]; then
            check_learning_health
            run_quality_gate_if_needed
            checks_since_learning=0
        fi
    done

    wait "$pid" 2>/dev/null
    local exit_code=$?

    log "Running final learning health check..."
    check_learning_health

    return $exit_code
}

log "=========================================="
log "Training watchdog started"
log "Config: $CONFIG_PATH"
log "Max restarts: $MAX_RESTARTS"
log "=========================================="

while [ "$restart_count" -le "$MAX_RESTARTS" ]; do
    latest_ckpt=$(find_latest_checkpoint)

    if [ -n "$latest_ckpt" ]; then
        step=$(get_checkpoint_step "$latest_ckpt")
        log "Found latest checkpoint at step $step"
    else
        log "No checkpoint found, starting fresh"
    fi

    start_training "$latest_ckpt"
    TRAIN_PID=$_STARTED_PID

    monitor_process "$TRAIN_PID"
    exit_code=$?

    if [ "$exit_code" -eq 0 ]; then
        log "Training completed successfully (exit code 0)!"
        clear_config_checkpoint
        break
    fi

    restart_count=$((restart_count + 1))
    log "ERROR: Training crashed with exit code $exit_code (crash #$restart_count/$MAX_RESTARTS)"

    last_step=$(grep "Training step" "$LOG_FILE" | tail -1 | grep -oP 'step \K[0-9]+' || echo "unknown")
    log "Last logged training step: $last_step"

    if [ "$restart_count" -gt "$MAX_RESTARTS" ]; then
        log "FATAL: Max restarts ($MAX_RESTARTS) exceeded. Giving up."
        clear_config_checkpoint
        exit 1
    fi

    log "Waiting ${RESTART_DELAY}s before restart..."
    sleep "$RESTART_DELAY"

    latest_ckpt=$(find_latest_checkpoint)
    if [ -n "$latest_ckpt" ]; then
        new_step=$(get_checkpoint_step "$latest_ckpt")
        log "Will resume from checkpoint step $new_step"
    fi
done

clear_config_checkpoint
log "Watchdog exiting."
