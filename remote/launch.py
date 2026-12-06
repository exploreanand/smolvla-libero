"""Start a long-running command on the Colab VM as a detached process.

Use this for anything that takes more than ~2 minutes (setup, training, evaluation).
A blocking `colab exec` would hold the kernel and every other exec would queue behind it.

Example (from the Mac):

    colab --auth=oauth2 exec -s vla <<'EOF'
    import sys; sys.path.insert(0, "/content/remote")
    from launch import launch
    launch([sys.executable, "/content/remote/setup_vm.py"], "/content/runs/setup.log")
    EOF

The process ID is written to <log>.pid so remote/status.py can tell whether it is still running.
"""

import os
import subprocess
from pathlib import Path


def launch(cmd, log_path, env_extra=None, cwd="/content"):
    """Run `cmd` (a list of strings) detached, appending stdout and stderr to `log_path`."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "egl")  # headless rendering for LIBERO / MuJoCo
    env["PYTHONUNBUFFERED"] = "1"
    if env_extra:
        env.update(env_extra)

    with open(log_path, "ab") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            cwd=cwd,
            start_new_session=True,  # survives kernel restarts and exec returning
        )

    Path(f"{log_path}.pid").write_text(str(proc.pid))
    print(f"launched pid={proc.pid} log={log_path}")
    return proc.pid
