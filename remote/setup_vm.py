#!/usr/bin/env python3
"""Install LeRobot with SmolVLA + LIBERO support on the Colab VM.

Run it detached via launch.py (pip installs take several minutes):

    launch([sys.executable, "/content/remote/setup_vm.py"], "/content/runs/setup.log")

On success it writes /content/runs/env.json (versions, for the README) and the marker
/content/runs/SETUP_OK. Safe to re-run: it skips the clone and pip only re-checks packages.
"""

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

RUNS = Path("/content/runs")
REPO = Path("/content/lerobot")
MARKER = RUNS / "SETUP_OK"

os.environ.setdefault("MUJOCO_GL", "egl")
RUNS.mkdir(parents=True, exist_ok=True)
MARKER.unlink(missing_ok=True)


def sh(cmd, check=True):
    shown = cmd if isinstance(cmd, str) else " ".join(cmd)
    print(f"+ {shown}", flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=check)


def out(cmd):
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (result.stdout or result.stderr).strip()


sh("nvidia-smi")

if not REPO.exists():
    sh(["git", "clone", "https://github.com/huggingface/lerobot.git", str(REPO)])

sh([sys.executable, "-m", "pip", "install", "-e", f"{REPO}[smolvla,libero]"])

# Fatal checks: the two CLIs we rely on, and a CUDA-enabled torch.
sh([sys.executable, "-c",
    "import torch; assert torch.cuda.is_available(), 'CUDA not available'; "
    "print('torch', torch.__version__, 'cuda', torch.version.cuda)"])
sh("lerobot-train --help > /dev/null")
sh("lerobot-eval --help > /dev/null")

# Non-fatal: the smoke test (phase P2) is the real check for LIBERO + rendering.
sh([sys.executable, "-c", "import libero; print('libero import ok')"], check=False)

info = {
    "lerobot_commit": out(f"git -C {REPO} rev-parse HEAD"),
    "lerobot_version": out(f"{sys.executable} -m pip show lerobot | grep -i '^version'"),
    "python": platform.python_version(),
    "torch": out(f"{sys.executable} -c 'import torch; print(torch.__version__)'"),
    "cuda": out(f"{sys.executable} -c 'import torch; print(torch.version.cuda)'"),
    "gpu": out("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"),
    "mujoco_gl": os.environ.get("MUJOCO_GL"),
}
(RUNS / "env.json").write_text(json.dumps(info, indent=2))
MARKER.write_text("ok\n")
print(json.dumps(info, indent=2))
print("SETUP_OK", flush=True)
