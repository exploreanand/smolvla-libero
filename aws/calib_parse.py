#!/usr/bin/env python3
"""Turn a LeRobot training log into MAIN_STEPS and SAVE_FREQ for a fixed GPU budget (P3).

    .venv-aws/bin/python aws/calib_parse.py <train.log> [--budget-hours 2.5]

LeRobot logs one line per logging interval, e.g.
    step:100 smpl:6K ep:1 epch:0.01 loss:1.234 grdn:5.6 lr:1.0e-04 updt_s:0.412 data_s:0.003

`updt_s` is the optimiser-update time and `data_s` the dataloader wait, so wall-clock seconds per
step is their sum. We ignore everything at or below --warmup-steps because the first steps include
compilation, cuDNN autotuning and dataset cache warm-up, which are not representative.

The median is used rather than the mean: a single stall (checkpoint write, page cache miss) skews a
mean badly over only ~100 samples.
"""

import argparse
import re
import statistics
import sys
from pathlib import Path

STEP_RE = re.compile(r"step:\s*(\d+)")
UPDT_RE = re.compile(r"updt_s:\s*([0-9.]+)")
DATA_RE = re.compile(r"data_s:\s*([0-9.]+)")


def parse(path, warmup):
    samples = []
    text = Path(path).read_text(errors="replace")
    for line in re.split(r"[\r\n]+", text):
        m_step, m_updt = STEP_RE.search(line), UPDT_RE.search(line)
        if not (m_step and m_updt):
            continue
        step = int(m_step.group(1))
        if step <= warmup:
            continue
        data = DATA_RE.search(line)
        samples.append((step, float(m_updt.group(1)) + (float(data.group(1)) if data else 0.0)))
    return samples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log")
    p.add_argument("--budget-hours", type=float, default=2.5)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--save-minutes", type=float, default=22.5, help="target minutes per checkpoint")
    a = p.parse_args()

    samples = parse(a.log, a.warmup_steps)
    if not samples:
        sys.exit(f"no 'step:/updt_s:' lines after step {a.warmup_steps} in {a.log} — "
                 "check the log, the run may have died before steady state")

    times = [t for _, t in samples]
    s_per_step = statistics.median(times)
    budget_s = a.budget_hours * 3600

    save_freq = max(1, round(a.save_minutes * 60 / s_per_step))
    save_freq = int(round(save_freq / 100.0) * 100) or 100  # tidy multiple of 100
    main_steps = int(budget_s / s_per_step)
    main_steps -= main_steps % save_freq  # floor to a whole number of checkpoints

    print(f"samples (step > {a.warmup_steps}) : {len(times)}  "
          f"[steps {samples[0][0]}..{samples[-1][0]}]")
    print(f"seconds/step  median        : {s_per_step:.3f}")
    print(f"              mean          : {statistics.mean(times):.3f}")
    print(f"              min / max     : {min(times):.3f} / {max(times):.3f}")
    print(f"steps per hour              : {3600 / s_per_step:.0f}")
    print()
    print(f"SAVE_FREQ                   : {save_freq}  "
          f"(~{save_freq * s_per_step / 60:.1f} min per checkpoint)")
    print(f"MAIN_STEPS ({a.budget_hours} h budget) : {main_steps}  "
          f"(~{main_steps * s_per_step / 3600:.2f} h, "
          f"{main_steps // save_freq} checkpoints)")


if __name__ == "__main__":
    main()
