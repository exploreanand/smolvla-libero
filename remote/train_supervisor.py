#!/usr/bin/env python3
"""Start or resume `lerobot-train` on the Colab VM and mirror checkpoints to Google Drive.

Run it detached via launch.py, e.g.:

    launch([sys.executable, "/content/remote/train_supervisor.py",
            "--run-name", "main", "--steps", "20000", "--save-freq", "2500"],
           "/content/runs/main.supervisor.log")

What it does
- Fresh start: no checkpoint locally or on Drive, so it starts `lerobot-train` from scratch.
- Resume: if a finished checkpoint exists locally, or (on a new VM) on Drive, it restores it
  and runs `lerobot-train --config_path=<ckpt>/pretrained_model/train_config.json --resume=true`.
  LeRobot then reloads the weights, optimizer, scheduler and step counter. The saved config
  wins on resume, so changing --steps or --batch-size needs a new --run-name.
- While training: every --poll-s seconds it copies the newest *finished* checkpoint to
  /content/drive/MyDrive/smolvla-libero/<run>/checkpoints/<step>/ (keeping --keep-on-drive
  of them), plus the training log and SUPERVISOR_STATUS.json.

Status file: /content/runs/<run>.status.json (mirrored to Drive as SUPERVISOR_STATUS.json).
It lives next to the run dir, not inside it, because lerobot-train refuses a fresh start
when output_dir already exists.
"""

import argparse
import json
import os
import threading
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

DRIVE_MYDRIVE = Path("/content/drive/MyDrive")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    print(f"[supervisor {now()}] {msg}", flush=True)


def step_dirs(root):
    """Checkpoint folders named by step (e.g. 002500), oldest first; skips 'last' and temp dirs."""
    if not root.is_dir():
        return []
    dirs = [d for d in root.iterdir() if d.is_dir() and not d.is_symlink() and d.name.isdigit()]
    return sorted(dirs, key=lambda d: int(d.name))


def is_finished(ckpt, settle_s):
    """Weights, train config and optimizer state exist, and nothing was written for settle_s."""
    required = [
        ckpt / "pretrained_model" / "model.safetensors",
        ckpt / "pretrained_model" / "train_config.json",
        ckpt / "training_state",
    ]
    if not all(p.exists() for p in required):
        return False
    if not any((ckpt / "training_state").iterdir()):
        return False
    newest = max(p.stat().st_mtime for p in ckpt.rglob("*"))
    return time.time() - newest >= settle_s


def point_last_at(ckpt_root, name):
    """Make checkpoints/last a relative symlink to checkpoints/<name>, as LeRobot does."""
    last = ckpt_root / "last"
    if last.is_symlink() or last.is_file():
        last.unlink()
    elif last.is_dir():
        # Storage syncs (e.g. SageMaker checkpoint_s3_uri restores) may turn the symlink into a real folder.
        shutil.rmtree(last)
    last.symlink_to(name)


def mirror_checkpoint(src, drive_run, keep):
    """Copy one finished checkpoint to Drive atomically (temp dir, then rename) and prune old ones."""
    dst_root = drive_run / "checkpoints"
    dst_root.mkdir(parents=True, exist_ok=True)
    dst = dst_root / src.name
    if dst.exists():
        return False
    tmp = dst_root / f".tmp_{src.name}"
    if tmp.exists():
        shutil.rmtree(tmp)
    started = time.time()
    shutil.copytree(src, tmp, symlinks=False)
    tmp.rename(dst)
    (drive_run / "LATEST").write_text(src.name + "\n")
    older = [d for d in step_dirs(dst_root) if d.name != src.name]
    for d in older[: max(0, len(older) - (keep - 1))]:
        shutil.rmtree(d, ignore_errors=True)
    log(f"mirrored checkpoint {src.name} to Drive in {time.time() - started:.0f}s")
    return True


def restore_from_drive(drive_run, local_run):
    """Copy the newest Drive checkpoint into the local run. Returns its name, or None."""
    latest = drive_run / "LATEST"
    if not latest.exists():
        return None
    name = latest.read_text().strip()
    src = drive_run / "checkpoints" / name
    if not src.is_dir():
        log(f"Drive LATEST points at {name}, but that folder is missing")
        return None
    ckpt_root = local_run / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    dst = ckpt_root / name
    if not dst.exists():
        log(f"restoring checkpoint {name} from Drive")
        shutil.copytree(src, dst)
    point_last_at(ckpt_root, name)
    return name


def pid_alive(pid_file):
    try:
        pid = int(pid_file.read_text().strip())
        os.kill(pid, 0)
        return True
    except (FileNotFoundError, ValueError, ProcessLookupError, PermissionError):
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--save-freq", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--init", default="vlm",
                   help="'vlm' = LeRobot's documented LIBERO recipe (pretrained SmolVLM2 backbone, "
                        "new action expert); anything else is passed as --policy.path (e.g. lerobot/smolvla_base)")
    p.add_argument("--dataset", default="lerobot/libero")
    p.add_argument("--video-backend", default="pyav",
                   help="torchcodec's prebuilt .so does not load against the ffmpeg "
                        "in the SageMaker DLC, so pyav is the default here")
    p.add_argument("--local-root", default="/content/runs")
    p.add_argument("--drive-root", default=str(DRIVE_MYDRIVE / "smolvla-libero"))
    p.add_argument("--keep-on-drive", type=int, default=1)
    p.add_argument("--poll-s", type=int, default=60)
    p.add_argument("--settle-s", type=int, default=60)
    p.add_argument("--no-drive", action="store_true", help="do not mirror to Drive (e.g. calibration runs)")
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                   help="extra lerobot-train flags for a fresh start, e.g. --extra --num_workers=8")
    a = p.parse_args()

    local_root = Path(a.local_root)
    local_root.mkdir(parents=True, exist_ok=True)
    local_run = local_root / a.run_name
    ckpt_root = local_run / "checkpoints"
    drive_run = Path(a.drive_root) / a.run_name
    train_log = local_root / f"{a.run_name}.train.log"
    train_pid = local_root / f"{a.run_name}.train.log.pid"  # same naming as launch.py, so status.py finds it
    # Kept next to (not inside) the run dir: lerobot-train refuses to start fresh if output_dir exists.
    status_file = local_root / f"{a.run_name}.status.json"

    use_drive = not a.no_drive and DRIVE_MYDRIVE.is_dir()
    if not a.no_drive and not use_drive:
        log("WARNING: Google Drive is not mounted at /content/drive. Checkpoints stay on this VM only. "
            "Ask the user to run: colab --auth=oauth2 drivemount -s <session>")

    if pid_alive(train_pid):
        log(f"lerobot-train for run '{a.run_name}' is already running; not starting another one")
        sys.exit(1)

    # A checkpoint that was being written when the VM or process died is incomplete: set it aside.
    for d in step_dirs(ckpt_root):
        if not is_finished(d, settle_s=0):
            aside = local_root / f"{a.run_name}.incomplete-{d.name}-{int(time.time())}"
            log(f"checkpoint {d.name} is incomplete; moving it to {aside}")
            d.rename(aside)

    # Decide: resume from a local checkpoint, resume from Drive, or start fresh.
    finished_local = [d for d in step_dirs(ckpt_root) if is_finished(d, settle_s=0)]
    resumed_from = None
    if finished_local:
        resumed_from = finished_local[-1].name
        point_last_at(ckpt_root, resumed_from)
        log(f"resuming from local checkpoint {resumed_from}")
    elif use_drive:
        resumed_from = restore_from_drive(drive_run, local_run)

    if resumed_from:
        cmd = [
            "lerobot-train",
            f"--config_path={ckpt_root / 'last' / 'pretrained_model' / 'train_config.json'}",
            "--resume=true",
        ]
    else:
        if local_run.exists():
            stale = local_root / f"{a.run_name}.stale-{int(time.time())}"
            log(f"no usable checkpoint; moving partial run dir to {stale}")
            local_run.rename(stale)
        policy_flags = (
            ["--policy.type=smolvla", "--policy.load_vlm_weights=true"]
            if a.init == "vlm"
            else [f"--policy.path={a.init}"]
        )
        cmd = [
            "lerobot-train",
            *policy_flags,
            "--policy.push_to_hub=false",
            "--policy.device=cuda",
            f"--dataset.repo_id={a.dataset}",
            f"--dataset.video_backend={a.video_backend}",
            f"--output_dir={local_run}",
            f"--job_name={a.run_name}",
            f"--steps={a.steps}",
            f"--save_freq={a.save_freq}",
            f"--batch_size={a.batch_size}",
            f"--seed={a.seed}",
            "--trackio.enable=false",  # LeRobot 0.7.1 replaced wandb with trackio
            *a.extra,
        ]

    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "egl")
    env["PYTHONUNBUFFERED"] = "1"
    log("starting: " + " ".join(cmd))
    with open(train_log, "ab") as lf:
        lf.write(f"\n===== supervisor start {now()} resume_from={resumed_from} =====\n".encode())
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, env=env, cwd=str(local_root))
    train_pid.write_text(str(proc.pid))

    def pump():
        """Tee lerobot-train's output to the log file *and* our stdout.

        Writing only to a file means the output is invisible until the file is synced to
        storage, which can lag by a long way; forwarding to stdout puts it in CloudWatch live.
        read1() is used rather than readline() because tqdm emits carriage returns without
        newlines, which would otherwise block until the bar finished.
        """
        with open(train_log, "ab") as out:
            while True:
                chunk = proc.stdout.read1(8192)
                if not chunk:
                    break
                out.write(chunk)
                out.flush()
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()

    threading.Thread(target=pump, daemon=True).start()

    def write_status(state, returncode=None):
        newest_local = step_dirs(ckpt_root)
        status = {
            "run": a.run_name,
            "state": state,
            "returncode": returncode,
            "updated": now(),
            "resumed_from": resumed_from,
            "target_steps": a.steps,
            "newest_local_checkpoint": newest_local[-1].name if newest_local else None,
            "newest_drive_checkpoint": last_mirrored,
            "drive_mirror": use_drive,
            "train_log": str(train_log),
        }
        status_file.write_text(json.dumps(status, indent=2))
        if use_drive:
            try:
                drive_run.mkdir(parents=True, exist_ok=True)
                shutil.copy2(status_file, drive_run / "SUPERVISOR_STATUS.json")
                shutil.copy2(train_log, drive_run / train_log.name)
            except OSError as e:
                log(f"could not copy status/log to Drive: {e}")

    # Newest checkpoint already on Drive (None when not mirroring).
    last_mirrored = None
    if use_drive and (drive_run / "LATEST").exists():
        last_mirrored = (drive_run / "LATEST").read_text().strip()

    def mirror_newest(settle_s):
        nonlocal last_mirrored
        if not use_drive:
            return
        finished = [d for d in step_dirs(ckpt_root) if is_finished(d, settle_s)]
        if finished and finished[-1].name != last_mirrored:
            try:
                mirror_checkpoint(finished[-1], drive_run, a.keep_on_drive)
                last_mirrored = finished[-1].name
            except OSError as e:
                log(f"Drive mirror failed (will retry next poll): {e}")

    write_status("running")
    while True:
        rc = proc.poll()
        if rc is not None:
            mirror_newest(settle_s=0)
            write_status("done" if rc == 0 else "failed", rc)
            log(f"lerobot-train exited with code {rc}")
            train_pid.unlink(missing_ok=True)
            sys.exit(rc)
        mirror_newest(a.settle_s)
        write_status("running")
        time.sleep(a.poll_s)


if __name__ == "__main__":
    main()
