"""One-screen status of the Colab VM. Quick (a few seconds), so it is safe to run with exec:

    colab --auth=oauth2 exec -s vla -f remote/status.py

Shows GPU use, disk, whether Drive is mounted, every detached job launched via launch.py or
train_supervisor.py (alive or not, plus the last log lines), each run's supervisor status,
and the newest checkpoint mirrored to Drive.
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

RUNS = Path("/content/runs")
DRIVE_PROJECT = Path("/content/drive/MyDrive/smolvla-libero")
TAIL = 6


def pid_alive(pid_file):
    try:
        os.kill(int(pid_file.read_text().strip()), 0)
        return True
    except (FileNotFoundError, ValueError, ProcessLookupError, PermissionError):
        return False


def tail(path, n=TAIL):
    """Last n non-empty lines, treating carriage returns (progress bars) as line breaks."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 20000))
            text = f.read().decode("utf-8", "replace")
    except FileNotFoundError:
        return ["(no log yet)"]
    lines = [ln.strip() for ln in re.split(r"[\r\n]+", text) if ln.strip()]
    return lines[-n:]


def gpu_line():
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"nvidia-smi failed: {e}"


print("GPU   :", gpu_line())
du = shutil.disk_usage("/content")
print(f"Disk  : {du.free / 1e9:.0f} GB free of {du.total / 1e9:.0f} GB")
print("Drive :", "mounted" if Path("/content/drive/MyDrive").is_dir() else "NOT mounted")
print("Setup :", "done" if (RUNS / "SETUP_OK").exists() else "not done")

for pid_file in sorted(RUNS.glob("*.pid")):
    log_file = Path(str(pid_file)[: -len(".pid")])
    state = "RUNNING" if pid_alive(pid_file) else "exited"
    print(f"\n== {log_file.name} [{state}]")
    for line in tail(log_file):
        print("   ", line[:220])

for status_file in sorted(RUNS.glob("*.status.json")):
    try:
        s = json.loads(status_file.read_text())
    except (OSError, json.JSONDecodeError):
        continue
    print(f"\n== run '{s.get('run')}': state={s.get('state')} rc={s.get('returncode')} "
          f"target_steps={s.get('target_steps')} local_ckpt={s.get('newest_local_checkpoint')} "
          f"drive_ckpt={s.get('newest_drive_checkpoint')} updated={s.get('updated')}")

if DRIVE_PROJECT.is_dir():
    for latest in sorted(DRIVE_PROJECT.glob("*/LATEST")):
        print(f"\nDrive : {latest.parent.name} newest checkpoint = {latest.read_text().strip()}")
