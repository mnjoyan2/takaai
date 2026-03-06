"""Training health checker -- parses log file and reports learning issues.

Exit codes:
  0 = healthy
  1 = warning (logged but training continues)
  2 = critical (training should be stopped)
"""

import re
import sys

LOG_FILE = sys.argv[1] if len(sys.argv) > 1 else "/root/inworld-tts/training_russian_50k.log"

LOSS_PLATEAU_WINDOW = 2000
LOSS_PLATEAU_THRESHOLD = 0.001
EVAL_LOSS_INCREASE_WINDOW = 5
EVAL_LOSS_INCREASE_THRESHOLD = 0.5
TRAIN_LOSS_SPIKE_THRESHOLD = 5.0

STEP_RE = re.compile(
    r"Training step (\d+):.*'train_total_loss': ([\d.]+).*'train_accum_total_loss': ([\d.]+)"
)
EVAL_RE = re.compile(
    r"Eval step (\d+):.*'eval_total_loss': ([\d.]+)"
)
GRAD_RE = re.compile(
    r"LoRA gradient check: (\d+)/(\d+) lora_B params have non-zero gradients"
)

train_steps = []
eval_steps = []
grad_ok = None

with open(LOG_FILE) as f:
    for line in f:
        m = STEP_RE.search(line)
        if m:
            train_steps.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
            continue
        m = EVAL_RE.search(line)
        if m:
            eval_steps.append((int(m.group(1)), float(m.group(2))))
            continue
        m = GRAD_RE.search(line)
        if m:
            grad_ok = (int(m.group(1)), int(m.group(2)))

issues = []
warnings = []

if grad_ok:
    nonzero, total = grad_ok
    if nonzero < total:
        issues.append(f"CRITICAL: Only {nonzero}/{total} LoRA params have gradients!")
    else:
        print(f"OK: Gradient check passed ({nonzero}/{total})")
else:
    warnings.append("No LoRA gradient check found in log")

if len(train_steps) >= 2:
    first_loss = train_steps[0][2]
    latest_loss = train_steps[-1][2]
    current_step = train_steps[-1][0]
    step_loss = train_steps[-1][1]

    print(f"OK: Training at step {current_step}, accum_loss={latest_loss:.4f} (started at {first_loss:.4f})")

    if step_loss > TRAIN_LOSS_SPIKE_THRESHOLD:
        issues.append(
            f"CRITICAL: Train loss spiked to {step_loss:.4f} at step {current_step} "
            f"(threshold: {TRAIN_LOSS_SPIKE_THRESHOLD})"
        )

    if len(train_steps) > LOSS_PLATEAU_WINDOW // 10:
        window_start_idx = max(0, len(train_steps) - LOSS_PLATEAU_WINDOW // 10)
        old_loss = train_steps[window_start_idx][2]
        delta = old_loss - latest_loss
        old_step = train_steps[window_start_idx][0]
        if abs(delta) < LOSS_PLATEAU_THRESHOLD and current_step > 5000:
            warnings.append(
                f"Loss plateau: accum_loss changed only {delta:+.6f} "
                f"over steps {old_step}-{current_step}"
            )
        else:
            print(f"OK: Loss delta={delta:+.6f} over steps {old_step}-{current_step}")

if len(eval_steps) >= 2:
    first_eval = eval_steps[0]
    latest_eval = eval_steps[-1]
    best_eval = min(eval_steps, key=lambda x: x[1])

    print(f"OK: Eval loss: {first_eval[1]:.4f} (step {first_eval[0]}) -> {latest_eval[1]:.4f} (step {latest_eval[0]}), best={best_eval[1]:.4f} (step {best_eval[0]})")

    if len(eval_steps) >= EVAL_LOSS_INCREASE_WINDOW:
        recent_evals = eval_steps[-EVAL_LOSS_INCREASE_WINDOW:]
        all_increasing = all(
            recent_evals[i][1] > recent_evals[i - 1][1]
            for i in range(1, len(recent_evals))
        )
        if all_increasing:
            increase = recent_evals[-1][1] - recent_evals[0][1]
            warnings.append(
                f"Eval loss increasing for {EVAL_LOSS_INCREASE_WINDOW} consecutive evals "
                f"({recent_evals[0][1]:.4f} -> {recent_evals[-1][1]:.4f}, +{increase:.4f})"
            )

    if latest_eval[1] > first_eval[1] + EVAL_LOSS_INCREASE_THRESHOLD:
        issues.append(
            f"CRITICAL: Eval loss significantly worse than start "
            f"({latest_eval[1]:.4f} vs {first_eval[1]:.4f})"
        )

print()
if issues:
    for i in issues:
        print(f"ISSUE: {i}")
if warnings:
    for w in warnings:
        print(f"WARNING: {w}")

if not issues and not warnings:
    print("HEALTHY: All checks passed")
    sys.exit(0)
elif issues:
    print(f"\nRESULT: {len(issues)} critical issue(s), {len(warnings)} warning(s)")
    sys.exit(2)
else:
    print(f"\nRESULT: {len(warnings)} warning(s)")
    sys.exit(1)
