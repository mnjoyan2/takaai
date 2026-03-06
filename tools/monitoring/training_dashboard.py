import json
import os
import re
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="TTS Training Dashboard")

LOG_FILE = os.environ.get("TRAINING_LOG_FILE", "/root/inworld-tts/training_russian_50k.log")
EXPERIMENT_DIR = os.environ.get("EXPERIMENT_DIR", "/root/inworld-tts/experiments")
MAX_STEPS = int(os.environ.get("TRAINING_MAX_STEPS", "50000"))


def _read_log_tail(lines: int = 200) -> list[str]:
    if not os.path.exists(LOG_FILE):
        return []
    with open(LOG_FILE, "r", encoding="utf-8", errors="replace") as f:
        all_lines = f.readlines()
    return all_lines[-lines:] if len(all_lines) > lines else all_lines


def _read_log_head(lines: int = 100) -> list[str]:
    if not os.path.exists(LOG_FILE):
        return []
    with open(LOG_FILE, "r", encoding="utf-8", errors="replace") as f:
        return f.readlines()[:lines]


def _parse_log_timestamp(line: str) -> str | None:
    match = re.match(r"^I(\d{4}) (\d{2}):(\d{2}):(\d{2})", line)
    if not match:
        return None
    md, hour, minute, second = match.group(1), match.group(2), match.group(3), match.group(4)
    return f"{md[:2]}-{md[2:]} {hour}:{minute}:{second}"


def _parse_training_step(line: str) -> dict | None:
    match = re.search(r"Training step (\d+): (.+)$", line)
    if not match:
        return None
    step = int(match.group(1))
    try:
        metrics = eval(match.group(2))
        return {"step": step, **metrics}
    except Exception:
        return {"step": step, "raw": match.group(2)}


def _parse_eval_step(line: str) -> dict | None:
    match = re.search(r"Eval step (\d+): (\{.+\})$", line)
    if not match:
        return None
    step = int(match.group(1))
    try:
        metrics = eval(match.group(2))
        return {"step": step, **metrics}
    except Exception:
        return {"step": step, "raw": match.group(2)}


@app.get("/api/logs")
def get_logs(lines: int = 200):
    return {"lines": _read_log_tail(lines)}


@app.get("/api/metrics")
def get_metrics():
    log_lines = _read_log_tail(500)
    head_lines = _read_log_head(50) if os.path.exists(LOG_FILE) else []
    train_metrics = []
    eval_metrics = []
    start_time_str = None
    for line in head_lines:
        if start_time_str is None:
            ts = _parse_log_timestamp(line)
            if ts:
                start_time_str = ts
                break
    for line in log_lines:
        if "Training step" in line:
            m = _parse_training_step(line)
            if m:
                train_metrics.append(m)
        elif "Eval step" in line and "Starting" not in line:
            m = _parse_eval_step(line)
            if m:
                eval_metrics.append(m)
    latest_step = train_metrics[-1]["step"] if train_metrics else 0
    step_time = train_metrics[-1].get("train_step_time") if train_metrics else None
    remaining_steps = max(0, MAX_STEPS - latest_step)
    estimated_remaining_sec = int(remaining_steps * step_time) if step_time and step_time > 0 else None
    return {
        "train": train_metrics[-50:],
        "eval": eval_metrics[-20:],
        "latest_step": latest_step,
        "start_time": start_time_str,
        "max_steps": MAX_STEPS,
        "estimated_remaining_sec": estimated_remaining_sec,
        "step_time": step_time,
    }


@app.get("/api/status")
def get_status():
    running = False
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, "r", encoding="utf-8", errors="replace") as f:
                f.seek(0, 2)
                size = f.tell()
        except Exception:
            size = 0
    else:
        size = 0
    return {
        "log_file": LOG_FILE,
        "log_exists": os.path.exists(LOG_FILE),
        "log_size": size,
    }


@app.get("/", response_class=HTMLResponse)
def dashboard():
    html = Path(__file__).parent / "dashboard.html"
    return HTMLResponse(content=html.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8765)
