#!/usr/bin/env python3
"""SageMaker training-job entrypoint for the SmolVLA/LIBERO project.

Dispatched by the `phase` hyperparameter. See AWS-SAGEMAKER.md for the container contract.

It reproduces the /content layout the other remote/*.py helpers assume, so train_supervisor.py
and status.py work unchanged:

    /opt/ml/input/data/code  -> /content/remote
    /opt/ml/checkpoints      -> /content/runs     (synced to S3 *during* the job)
    /opt/ml/output/data      -> artifacts tarred to S3 at job end

Rendering is needed only to roll out LIBERO episodes; training reads recorded video from the
dataset. A rendering failure therefore blocks evaluations, never training.

Phases:
    smoke       P2 render check + single-episode lerobot-eval (short, ml.g5.2xlarge)
    calib       P3 calibration run to measure seconds/step
    train       P4 main training, then P5 evaluation of the final checkpoint
    evalpub     P4b baseline + n_action_steps ablation on the published checkpoint
"""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

CODE = Path("/opt/ml/input/data/code")
CKPT = Path("/opt/ml/checkpoints")
OUT = Path("/opt/ml/output/data")
MODEL = Path("/opt/ml/model")
CONTENT = Path("/content")
REPO = Path("/opt/ml/lerobot")
# Survives between jobs that share a warm pool, unlike the rest of the container filesystem.
WARMCACHE = Path("/opt/ml/sagemaker/warmpoolcache")

RENDER_BACKEND = None  # resolved once per job by resolve_render_backend()
LEROBOT_SOURCE = "unknown"  # set by install_lerobot(); recorded in env.json

PUBLISHED = "HuggingFaceVLA/smolvla_libero"
SUITE = "libero_spatial"
SEED = 1000


def run(cmd, check=True, env=None, cwd=None):
    shown = cmd if isinstance(cmd, str) else " ".join(str(c) for c in cmd)
    print(f"+ {shown}", flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=check, env=env, cwd=cwd)


def out(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout or r.stderr).strip()


def cache_env(env):
    """Point pip and HuggingFace at the warm-pool cache so later jobs skip the downloads."""
    (WARMCACHE / "pip").mkdir(parents=True, exist_ok=True)
    (WARMCACHE / "hf").mkdir(parents=True, exist_ok=True)
    env["PIP_CACHE_DIR"] = str(WARMCACHE / "pip")
    env["HF_HOME"] = str(WARMCACHE / "hf")
    return env


def job_env(render=True):
    """Environment for every child job: unbuffered, cached, with the resolved render backend."""
    env = cache_env(os.environ.copy())
    env["PYTHONUNBUFFERED"] = "1"
    if render:
        env["MUJOCO_GL"] = RENDER_BACKEND or "egl"
    return env


# --------------------------------------------------------------------------- setup


def link_content():
    CONTENT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for link, target in ((CONTENT / "remote", CODE), (CONTENT / "runs", CKPT)):
        if link.is_symlink() or link.exists():
            continue
        link.symlink_to(target)
    print(f"linked {CONTENT}/remote -> {CODE}, {CONTENT}/runs -> {CKPT}", flush=True)


def apt_refresh():
    """Refresh package lists, working around a /tmp the apt sandbox user cannot write.

    The DLC image ships /tmp without the usual 1777 mode, so apt-key cannot create its temp
    config and every repository is reported as unsigned ("Unable to locate package ..." for
    everything). Fixing the mode and dropping the sandbox user makes apt work normally.
    """
    run("chmod 1777 /tmp", check=False)
    r = subprocess.run("apt-get -o APT::Sandbox::User=root update -qq",
                       shell=True, capture_output=True, text=True)
    err = (r.stderr or "")
    print((r.stdout or "").strip()[-1500:], flush=True)
    if "not signed" in err or r.returncode != 0:
        print(f"apt update still unhappy, continuing anyway:\n{err.strip()[-1500:]}", flush=True)
        return False
    return True


def apt_install(packages):
    run(f"apt-get install -y -qq -o APT::Sandbox::User=root {packages}", check=False)


def apt_deps():
    """MuJoCo/EGL rendering libraries. Containers run as root, so no sudo."""
    apt_refresh()
    apt_install("libegl1 libgl1 libglfw3 libglib2.0-0 ffmpeg "
                "libavcodec-dev libavformat-dev libavutil-dev libswscale-dev "
                "libjpeg-turbo8 libpng16-16")


RENDER_TEST = (
    "import mujoco;"
    "m=mujoco.MjModel.from_xml_string("
    "'<mujoco><worldbody><body><geom size=\"0.1\"/></body></worldbody></mujoco>');"
    "d=mujoco.MjData(m);r=mujoco.Renderer(m,64,64);r.update_scene(d);"
    "img=r.render();print('render ok',img.shape)"
)


def try_backend(backend):
    env = cache_env(os.environ.copy())
    env["MUJOCO_GL"] = backend
    print(f"-- testing offscreen render with MUJOCO_GL={backend}", flush=True)
    r = subprocess.run([sys.executable, "-c", RENDER_TEST], env=env,
                       capture_output=True, text=True, timeout=300)
    print((r.stdout or "").strip()[-2000:], flush=True)
    if r.returncode != 0:
        print((r.stderr or "").strip()[-2000:], flush=True)
    return r.returncode == 0


def resolve_render_backend():
    """Pick egl if the NVIDIA EGL driver is present and actually renders, else fall back to osmesa.

    Recorded to render_backend.json so RESULTS.md can note a software-rendering fallback.
    """
    global RENDER_BACKEND
    libegl = out("ldconfig -p | grep -i libEGL_nvidia || true")
    if not libegl:
        libegl = out("ls /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so* 2>/dev/null || true")
    loader = out("ldconfig -p | grep -i 'libEGL.so' || true")
    print(f"libEGL_nvidia (driver): {libegl or 'NOT FOUND'}", flush=True)
    print(f"libEGL.so     (loader): {loader or 'NOT FOUND'}", flush=True)

    chosen, note = None, ""
    if libegl and try_backend("egl"):
        chosen, note = "egl", "hardware EGL rendering"
    else:
        note = "EGL unavailable or failed its render test; falling back to software rendering"
        print(f"-- {note}", flush=True)
        apt_refresh()
        apt_install("libosmesa6 libosmesa6-dev")
        if try_backend("osmesa"):
            chosen, note = "osmesa", "software (osmesa) rendering - slower; note this in RESULTS.md"

    RENDER_BACKEND = chosen
    info = {"backend": chosen, "libegl_nvidia": bool(libegl), "note": note}
    try:
        (OUT / "render_backend.json").write_text(json.dumps(info, indent=2))
    except OSError:
        pass
    print(f"RENDER BACKEND = {chosen or 'NONE (rendering unavailable)'} - {note}", flush=True)
    return chosen


def cli_ok(env):
    """Both LeRobot CLIs must import cleanly; a bad torch/LeRobot pairing fails at import."""
    for cli in ("lerobot-train", "lerobot-eval"):
        if subprocess.run(f"{cli} --help > /dev/null 2>&1", shell=True, env=env).returncode != 0:
            return False
    return True


def install_lerobot():
    """Install LeRobot without letting pip replace the preinstalled CUDA torch build.

    git HEAD can require a newer torch than the image ships (it has used inductor options that
    only exist in later releases), so if HEAD's CLIs will not import we fall back to the newest
    published release, which is pinned against a known-good torch. Whichever works is recorded in
    env.json, because the write-up has to state exactly what was run.
    """
    global LEROBOT_SOURCE
    torch_version = out(f"{sys.executable} -c 'import torch; print(torch.__version__)'")
    print(f"preinstalled torch: {torch_version}", flush=True)

    # A constraint file is the only reliable way to stop a transitive dep from pulling a CPU wheel.
    constraint = Path("/opt/ml/pip-constraint.txt")
    constraint.write_text(f"torch=={torch_version}\n")
    env = job_env(render=False)
    env["PIP_CONSTRAINT"] = str(constraint)

    if not REPO.exists():
        run(["git", "clone", "--depth", "1", "https://github.com/huggingface/lerobot.git", str(REPO)])
    run([sys.executable, "-m", "pip", "install", "-q", "-e", f"{REPO}[smolvla,libero]"], env=env)
    LEROBOT_SOURCE = f"git HEAD ({out(f'git -C {REPO} rev-parse --short HEAD')})"

    # Fail loudly here rather than 20 minutes into training.
    run([sys.executable, "-c",
         "import torch; assert torch.cuda.is_available(), 'CUDA not available after install'; "
         "print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"],
        env=env)
    run([sys.executable, "-c", "import libero; print('libero import ok')"], check=False, env=env)

    if not cli_ok(env):
        print("\n!! LeRobot git HEAD will not import against this torch; "
              "falling back to the newest published release", flush=True)
        run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "lerobot"], check=False, env=env)
        run([sys.executable, "-m", "pip", "install", "-q", "lerobot[smolvla,libero]"], env=env)
        LEROBOT_SOURCE = "PyPI release (git HEAD rejected this torch)"
        if not cli_ok(env):
            sys.exit("neither LeRobot git HEAD nor the published release imports against "
                     f"torch {torch_version}; see the traceback above")
    print(f"LeRobot source: {LEROBOT_SOURCE}", flush=True)


LIBERO_CONFIG = Path.home() / ".libero" / "config.yaml"


def configure_libero():
    """Pre-write LIBERO's config so importing `libero.libero` does not prompt on stdin.

    On first use LIBERO asks "Do you want to specify a custom path for the dataset folder?"
    via input(), which raises EOFError in a container. Writing the config file first makes the
    import non-interactive. Importing the outer `libero` package is safe; only `libero.libero`
    prompts, so we can use it to locate the installation.
    """
    if LIBERO_CONFIG.exists():
        print(f"libero config already present at {LIBERO_CONFIG}", flush=True)
        return
    try:
        import libero
        base = Path(libero.__file__).resolve().parent
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: could not locate the libero package: {e}", flush=True)
        return
    inner = base / "libero"
    paths = {
        "benchmark_root": str(inner),
        "bddl_files": str(inner / "bddl_files"),
        "init_states": str(inner / "init_files"),
        "datasets": str(base.parent / "datasets"),
        "assets": str(inner / "assets"),
    }
    LIBERO_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    LIBERO_CONFIG.write_text("".join(f"{k}: {v}\n" for k, v in paths.items()))
    print(f"wrote {LIBERO_CONFIG}:\n{LIBERO_CONFIG.read_text()}", flush=True)
    run([sys.executable, "-c",
         "from libero.libero import benchmark; print('libero.libero import ok (no prompt)')"],
        check=False, env=job_env(render=False))


def write_env_json():
    info = {
        "lerobot_source": LEROBOT_SOURCE,
        "lerobot_commit": out(f"git -C {REPO} rev-parse HEAD"),
        "lerobot_version": out(f"{sys.executable} -m pip show lerobot | grep -i '^version'"),
        "python": platform.python_version(),
        "torch": out(f"{sys.executable} -c 'import torch; print(torch.__version__)'"),
        "cuda": out(f"{sys.executable} -c 'import torch; print(torch.version.cuda)'"),
        "gpu": out("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"),
        "mujoco_gl": "egl",
        "platform": "sagemaker-training-job",
        "instance": os.environ.get("SM_CURRENT_INSTANCE_TYPE", "unknown"),
        "image": os.environ.get("SAGEMAKER_CONTAINER_IMAGE", "unknown"),
    }
    (OUT / "env.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)


def record_eval_help():
    """P2 asks us to confirm the real flag names for this LeRobot version before evaluating."""
    help_text = out("lerobot-eval --help")
    (OUT / "lerobot_eval_help.txt").write_text(help_text)
    video_flags = sorted(set(re.findall(r"--[\w.]*video[\w.]*", help_text)))
    print(f"video-related eval flags: {video_flags}", flush=True)
    return video_flags


def record_policy_config():
    """P2/P6 want the published checkpoint's own n_action_steps and chunk_size."""
    code = (
        "import json;"
        "from huggingface_hub import hf_hub_download;"
        f"p=hf_hub_download('{PUBLISHED}','config.json');"
        "c=json.load(open(p));"
        "print(json.dumps({k:c.get(k) for k in "
        "['n_action_steps','chunk_size','freeze_vision_encoder','train_expert_only']}))"
    )
    text = out(f"{sys.executable} -c \"{code}\"")
    print(f"published checkpoint config: {text}", flush=True)
    try:
        (OUT / "published_policy_config.json").write_text(text)
    except OSError:
        pass
    return text


# ------------------------------------------------------------------- evaluation


def eval_cmd(policy_path, name, n_episodes, batch_size, task_ids=None, n_action_steps=None,
             seed=None):
    cmd = [
        "lerobot-eval",
        f"--policy.path={policy_path}",
        "--env.type=libero",
        f"--env.task={SUITE}",
        f"--eval.n_episodes={n_episodes}",
        f"--eval.batch_size={batch_size}",
        "--env.init_states=true",
        f"--seed={seed if seed is not None else SEED}",
        f"--output_dir={OUT / name}",
    ]
    if task_ids is not None:
        cmd.append(f"--env.task_ids={task_ids}")
    if n_action_steps is not None:
        cmd.append(f"--policy.n_action_steps={n_action_steps}")
    return cmd


def timed_eval(policy_path, name, **kw):
    started = time.time()
    rc = run(eval_cmd(policy_path, name, **kw), check=False, env=job_env()).returncode
    elapsed = time.time() - started
    print(f"[eval {name}] rc={rc} wall={elapsed:.0f}s", flush=True)
    (OUT / f"{name}.walltime.json").write_text(
        json.dumps({"name": name, "returncode": rc, "wall_seconds": round(elapsed, 1),
                    "policy": str(policy_path), **{k: str(v) for k, v in kw.items()}}, indent=2))
    return rc


def collect_videos(limit=6):
    """Copy a few rollout videos to a predictable place for P5's deliverable."""
    dest = OUT / "videos"
    dest.mkdir(parents=True, exist_ok=True)
    found = sorted(OUT.rglob("*.mp4"))
    for src in found:
        if dest in src.parents:
            continue
        target = dest / f"{src.parent.name}_{src.name}"
        if not target.exists():
            shutil.copy2(src, target)
    kept = sorted(dest.glob("*.mp4"))
    print(f"collected {len(kept)} videos (from {len(found)} found)", flush=True)
    return kept


def make_gifs(names, per_condition=2):
    """Convert one success and one failure rollout per condition to GIF, for the README.

    ffmpeg is on the container but not on the laptop, so this has to happen here. It runs
    after every evaluation has been published, and swallows its own errors: a GIF is a
    presentation nicety and must never cost us a result.
    """
    dest = OUT / "gifs"
    dest.mkdir(parents=True, exist_ok=True)
    made = []
    for name in names:
        info_path = OUT / name / "eval_info.json"
        if not info_path.exists():
            print(f"[gif] no eval_info.json for {name}, skipping", flush=True)
            continue
        try:
            info = json.loads(info_path.read_text())
        except Exception as e:  # noqa: BLE001
            print(f"[gif] unreadable eval_info for {name}: {e}", flush=True)
            continue
        picks = []
        for want in (True, False):
            for task in info.get("per_task", []):
                m = task.get("metrics", {})
                paths = m.get("video_paths") or []
                for i, ok in enumerate(m.get("successes", [])):
                    if bool(ok) is not want or i >= len(paths) or not paths[i]:
                        continue
                    src = Path(paths[i])
                    if src.exists():
                        picks.append((f"{name}_task{task.get('task_id')}_ep{i}_"
                                      f"{'SUCCESS' if want else 'FAIL'}", src))
                        break
                if picks and picks[-1][0].endswith("SUCCESS" if want else "FAIL"):
                    break
        for label, src in picks[:per_condition]:
            gif = dest / f"{label}.gif"
            rc = run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                      "-filter_complex",
                      "fps=10,scale=320:-1:flags=lanczos,split[a][b];"
                      "[a]palettegen[p];[b][p]paletteuse",
                      "-loop", "0", str(gif)], check=False).returncode
            if rc == 0 and gif.exists():
                made.append(gif)
                print(f"[gif] {gif.name} ({gif.stat().st_size // 1024} KiB)", flush=True)
            else:
                print(f"[gif] ffmpeg failed (rc={rc}) for {src}", flush=True)
    print(f"[gif] made {len(made)} gifs", flush=True)
    return made


# ----------------------------------------------------------------------- phases


def phase_smoke(args):
    """P2: prove rendering and policy I/O with a single episode. Short, on the cheap instance."""
    backend = resolve_render_backend()
    record_eval_help()
    record_policy_config()

    if backend is None:
        sys.exit("P2 FAILED: no working MuJoCo render backend (tried egl and osmesa). "
                 "Evaluations cannot run; training is unaffected.")

    print("\n===== P2 smoke test: 1 episode, task 0 =====", flush=True)
    rc = timed_eval(PUBLISHED, "smoke", n_episodes=1, batch_size=1, task_ids="[0]")
    videos = collect_videos()
    if rc != 0:
        sys.exit(f"P2 FAILED: lerobot-eval returned {rc}")
    if not videos:
        print("WARNING: smoke test produced no .mp4; check the video flag name", flush=True)
    print(f"P2 PASSED (render backend: {backend})", flush=True)


def supervisor_extra(args):
    """Extra lerobot-train flags. `--extra` is argparse.REMAINDER, so it must come last."""
    return ["--extra", *args.train_extra.split()] if args.train_extra else []


def phase_calib(args):
    """P3: measure steady-state seconds/step so MAIN_STEPS can be computed."""
    print(f"\n===== P3 calibration: {args.calib_steps} steps, batch {args.batch_size} =====", flush=True)
    rc = run([sys.executable, str(CODE / "train_supervisor.py"),
              "--run-name", "calib",
              "--steps", str(args.calib_steps),
              "--save-freq", "100000",
              "--batch-size", str(args.batch_size),
              "--local-root", str(CKPT),
              "--no-drive",
              *supervisor_extra(args)], check=False, env=job_env(render=False)).returncode
    log = CKPT / "calib.train.log"
    if log.exists():
        shutil.copy2(log, OUT / "calib.train.log")
    print(f"calibration rc={rc}; log copied to output", flush=True)
    if rc != 0:
        sys.exit(f"P3 FAILED: supervisor returned {rc}")


def s3_publish(root, subdir, publish_uri, label=""):
    """Upload a file or directory to <publish_uri>/<job>/<subdir>/ immediately.

    SageMaker only uploads /opt/ml/output/data when the job exits, so a long multi-condition
    evaluation would lose every finished condition if a later one crashed. Best-effort: a publish
    failure must never interrupt the remaining work.
    """
    if not publish_uri:
        return
    job = os.environ.get("TRAINING_JOB_NAME", "unknown-job")
    base = f"{publish_uri.rstrip('/')}/{job}/{subdir}"
    root = Path(root)
    try:
        import boto3
        bucket, _, prefix = base.replace("s3://", "").partition("/")
        s3 = boto3.client("s3")
        if root.is_dir():
            files = [f for f in root.rglob("*") if f.is_file()]
            rels = [f.relative_to(root) for f in files]
        elif root.is_file():
            files, rels = [root], [Path(root.name)]
        else:
            print(f"nothing to publish at {root}", flush=True)
            return
        for f, rel in zip(files, rels):
            s3.upload_file(str(f), bucket, f"{prefix}/{rel}")
        print(f"PUBLISHED {len(files)} files -> {base}/ {label}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: publish to {base} failed: {e}", flush=True)


def publish_training_outputs(args, extra_files=()):
    """Get the trained model to S3 before evaluation, so an eval failure cannot cost us the run.

    /opt/ml/model and /opt/ml/output/data are only tarred up when the job exits, so we push
    directly instead. Best-effort: a failure here must not kill a finished training run.
    """
    final = CKPT / args.run_name / "checkpoints" / "last" / "pretrained_model"
    job = os.environ.get("TRAINING_JOB_NAME", "unknown-job")
    if not args.publish_uri:
        print("no --publish-uri given; relying on the end-of-job artifact upload", flush=True)
        return
    base = f"{args.publish_uri.rstrip('/')}/{job}/final"
    try:
        import boto3
        bucket, _, prefix = base.replace("s3://", "").partition("/")
        s3 = boto3.client("s3")
        uploaded = 0
        for src in list(final.rglob("*")) + [Path(f) for f in extra_files]:
            if not src.is_file():
                continue
            rel = (src.relative_to(final.parent) if final in src.parents or src.parent == final
                   else Path(src.name))
            s3.upload_file(str(src), bucket, f"{prefix}/{rel}")
            uploaded += 1
        print(f"published {uploaded} files to {base}/", flush=True)
    except Exception as e:  # noqa: BLE001 - never let publishing kill a finished run
        print(f"WARNING: could not publish to {base}: {e}", flush=True)


def phase_train(args):
    """P4 main training, then P5 evaluation of the final checkpoint."""
    print(f"\n===== P4 training: {args.steps} steps, batch {args.batch_size} =====", flush=True)
    rc = run([sys.executable, str(CODE / "train_supervisor.py"),
              "--run-name", args.run_name,
              "--steps", str(args.steps),
              "--save-freq", str(args.save_freq),
              "--batch-size", str(args.batch_size),
              "--local-root", str(CKPT),
              "--no-drive",
              *supervisor_extra(args)], check=False, env=job_env(render=False)).returncode
    log = CKPT / f"{args.run_name}.train.log"
    if log.exists():
        shutil.copy2(log, OUT / f"{args.run_name}.train.log")
    if rc != 0:
        sys.exit(f"P4 FAILED: supervisor returned {rc}")

    final = CKPT / args.run_name / "checkpoints" / "last" / "pretrained_model"
    if not final.exists():
        sys.exit(f"P4 produced no checkpoint at {final}")

    # Deliverable: the final pretrained_model only, not training_state.
    MODEL.mkdir(parents=True, exist_ok=True)
    shutil.copytree(final, MODEL / "pretrained_model", dirs_exist_ok=True)
    cfg = final / "config.json"
    if cfg.exists():
        shutil.copy2(cfg, OUT / "ours_config.json")

    # Training is done and safe on disk - get it to S3 before risking anything else.
    extra = [q for q in (OUT / "calibration.json", OUT / f"{args.run_name}.train.log") if q.exists()]
    publish_training_outputs(args, extra_files=extra)

    # Rendering is resolved only now: a failure here costs the eval, not the training we just did.
    print("\n===== P5 evaluation of our checkpoint =====", flush=True)
    try:
        if resolve_render_backend() is None:
            print("SKIPPING P5 eval: no working render backend. Training outputs are already in "
                  "S3; evaluate this checkpoint in a separate g5 job.", flush=True)
            return
        timed_eval(final, "eval_ours", n_episodes=args.n_episodes, batch_size=args.batch_size_eval)
        collect_videos()
    except Exception as e:  # noqa: BLE001 - the trained model is the deliverable, not the eval
        print(f"P5 EVALUATION FAILED (non-fatal, training outputs kept): {type(e).__name__}: {e}",
              flush=True)


def phase_evalpub(args):
    """P4b: reproduction baseline plus the n_action_steps ablation, all in this one job."""
    if resolve_render_backend() is None:
        sys.exit("P4b FAILED: no working MuJoCo render backend (tried egl and osmesa).")
    record_eval_help()
    published_cfg = record_policy_config()
    try:
        default_nas = json.loads(published_cfg).get("n_action_steps")
    except (json.JSONDecodeError, AttributeError):
        default_nas = None
    print(f"published default n_action_steps = {default_nas}", flush=True)

    # The baseline runs at the checkpoint's own default; the ablation adds the others.
    settings = [("baseline_default", None)]
    for nas in (1, 10, 50):
        if nas == default_nas:
            print(f"n_action_steps={nas} equals the default; reusing the baseline run", flush=True)
            continue
        settings.append((f"ablation_nas{nas}", nas))

    for name, nas in settings:
        print(f"\n===== P4b {name} (n_action_steps={nas or 'default'}) =====", flush=True)
        timed_eval(PUBLISHED, name, n_episodes=args.n_episodes,
                   batch_size=args.batch_size_eval, n_action_steps=nas)
        # Publish straight away so a later condition crashing cannot cost us this one.
        s3_publish(OUT / name, name, args.publish_uri, label=f"[{name}]")
        s3_publish(OUT / f"{name}.walltime.json", name, args.publish_uri)
        print(f"===== P4b {name} DONE and published =====", flush=True)
    collect_videos()
    s3_publish(OUT / "videos", "videos", args.publish_uri)


def compute_budget(log_path, budget_hours, warmup=50, save_minutes=22.5):
    """Median seconds/step from a LeRobot log -> (MAIN_STEPS, SAVE_FREQ, s_per_step).

    Mirrors aws/calib_parse.py. The median, not the mean, because one checkpoint-write stall
    would skew a mean badly over only ~100 samples.
    """
    import statistics
    text = Path(log_path).read_text(errors="replace")
    samples, samples_split = [], []
    # LeRobot 0.7.1 reports progress through a tqdm bar rather than "step:/updt_s:" lines,
    # e.g. "Training: 67%|...| 100/150 [01:07<00:25, 1.92step/s]". Parse that first.
    for m in re.finditer(r"(\d+)/\d+ \[[^\]]*?([0-9.]+)\s*(step/s|s/step)\]", text):
        step, value, unit = int(m.group(1)), float(m.group(2)), m.group(3)
        if step <= warmup or value <= 0:
            continue
        samples.append(1.0 / value if unit == "step/s" else value)
    if samples:
        samples_split = [(t, 0.0) for t in samples]  # tqdm gives no updt/data breakdown
    for line in re.split(r"[\r\n]+", text):
        m_step = re.search(r"step:\s*(\d+)", line)
        m_updt = re.search(r"updt_s:\s*([0-9.]+)", line)
        if not (m_step and m_updt) or int(m_step.group(1)) <= warmup:
            continue
        m_data = re.search(r"data_s:\s*([0-9.]+)", line)
        u = float(m_updt.group(1))
        d = float(m_data.group(1)) if m_data else 0.0
        samples.append(u + d)
        samples_split.append((u, d))
    if not samples:
        return None, None, None
    updt = [u for u, _ in samples_split]
    data = [d for _, d in samples_split]
    if updt:
        share = 100 * statistics.median(data) / max(1e-9, statistics.median(samples))
        print(f"calibration split: updt_s median {statistics.median(updt):.3f}, "
              f"data_s median {statistics.median(data):.3f} ({share:.0f}% of step time)", flush=True)
    s_per_step = statistics.median(samples)
    save_freq = max(100, int(round(save_minutes * 60 / s_per_step / 100.0) * 100))
    main_steps = int(budget_hours * 3600 / s_per_step)
    main_steps -= main_steps % save_freq
    print(f"calibration: {len(samples)} samples, median {s_per_step:.3f} s/step "
          f"({3600 / s_per_step:.0f} steps/h)", flush=True)
    return main_steps, save_freq, s_per_step


def phase_calibtrain(args):
    """P3 then P4+P5 in one container start: avoids paying the dataset download twice."""
    phase_calib(args)

    main_steps, save_freq, s_per_step = compute_budget(OUT / "calib.train.log", args.budget_hours)
    if not main_steps:
        sys.exit("could not measure seconds/step from the calibration log; "
                 "not guessing a step budget for a 2.5 h run")
    (OUT / "calibration.json").write_text(json.dumps(
        {"seconds_per_step": round(s_per_step, 4), "steps_per_hour": round(3600 / s_per_step),
         "budget_hours": args.budget_hours, "main_steps": main_steps, "save_freq": save_freq,
         "batch_size": args.batch_size, "calib_steps": args.calib_steps}, indent=2))
    print(f"\nMAIN_STEPS={main_steps}  SAVE_FREQ={save_freq}  "
          f"({save_freq * s_per_step / 60:.1f} min per checkpoint, "
          f"{main_steps // save_freq} checkpoints)", flush=True)

    run("nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader",
        check=False)
    args.steps, args.save_freq = main_steps, save_freq
    phase_train(args)


def fetch_policy(uri, dest):
    """Download a pretrained_model/ directory from S3 so a separate job can evaluate it."""
    import boto3
    bucket, _, prefix = uri.replace("s3://", "").rstrip("/").partition("/")
    s3 = boto3.client("s3")
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            rel = Path(obj["Key"][len(prefix):].lstrip("/"))
            if not rel.name:
                continue
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, obj["Key"], str(dest / rel))
            n += 1
    print(f"downloaded {n} policy files from {uri} -> {dest}", flush=True)
    return dest


def phase_evalmodel(args):
    """Evaluate one policy across any combination of seeds and n_action_steps settings.

    Covers both the extra-seed baseline runs and our trained checkpoint, so there is one
    code path and one protocol for every number that reaches RESULTS.md.
    """
    if resolve_render_backend() is None:
        sys.exit("evalmodel FAILED: no working MuJoCo render backend")
    record_eval_help()

    policy = args.policy or PUBLISHED
    if policy.startswith("s3://"):
        policy = str(fetch_policy(policy, Path("/opt/ml/policy")))
    print(f"policy under evaluation: {policy}", flush=True)

    seeds = [int(x) for x in str(args.seeds or SEED).split(",") if x.strip()]
    nas_list = [None if x.strip() in ("", "default") else int(x)
                for x in str(args.nas_list or "default").split(",")]

    for nas in nas_list:
        for seed in seeds:
            tag = "default" if nas is None else f"nas{nas}"
            name = f"{args.label}_{tag}_seed{seed}"
            print(f"\n===== {name} (n_action_steps={nas or 'default'}, seed={seed}) =====", flush=True)
            timed_eval(policy, name, n_episodes=args.n_episodes,
                       batch_size=args.batch_size_eval, n_action_steps=nas, seed=seed)
            s3_publish(OUT / name, name, args.publish_uri, label=f"[{name}]")
            s3_publish(OUT / f"{name}.walltime.json", name, args.publish_uri)
            print(f"===== {name} DONE and published =====", flush=True)
    collect_videos()
    s3_publish(OUT / "videos", "videos", args.publish_uri)
    try:
        if make_gifs([f"{args.label}_{'default' if nas is None else f'nas{nas}'}_seed{seed}"
                      for nas in nas_list for seed in seeds]):
            s3_publish(OUT / "gifs", "gifs", args.publish_uri)
    except Exception as e:  # noqa: BLE001
        print(f"[gif] stage failed, ignoring: {type(e).__name__}: {e}", flush=True)


def phase_probe(args):
    """Loss probe on two checkpoints, then a short sanity evaluation of the newest one.

    The probe is deliberately non-fatal: a failure to measure loss must not cost us the
    sanity evaluation, which is the more important signal.
    """
    specs = [c.strip() for c in args.probe_checkpoints.split(",") if c.strip()]
    local = []
    for spec in specs:
        label, _, uri = spec.partition("=")
        dest = Path("/opt/ml/probe") / label
        local.append(f"{label}={fetch_policy(uri, dest) if uri.startswith('s3://') else uri}")

    print("\n===== loss probe =====", flush=True)
    rc = run([sys.executable, str(CODE / "loss_probe.py"),
              "--checkpoints", *local,
              "--frames", str(args.probe_frames),
              "--seed", str(args.probe_seed),
              "--out", str(OUT / "loss_probe.json")],
             check=False, env=job_env(render=False)).returncode
    if rc != 0:
        print("loss probe failed; continuing to the sanity evaluation", flush=True)
    s3_publish(OUT / "loss_probe.json", "loss_probe", args.publish_uri)

    if args.n_episodes <= 0:
        return
    print("\n===== sanity evaluation of the newest checkpoint =====", flush=True)
    if resolve_render_backend() is None:
        print("SKIPPING sanity eval: no render backend", flush=True)
        return
    newest_label, _, newest = local[-1].partition("=")
    name = f"sanity_{newest_label}_nas1"
    timed_eval(newest, name, n_episodes=args.n_episodes,
               batch_size=args.batch_size_eval, n_action_steps=1)
    s3_publish(OUT / name, name, args.publish_uri, label=f"[{name}]")
    s3_publish(OUT / f"{name}.walltime.json", name, args.publish_uri)
    print(f"===== {name} DONE and published =====", flush=True)


PHASES = {"smoke": phase_smoke, "probe": phase_probe, "calib": phase_calib, "calibtrain": phase_calibtrain,
          "train": phase_train, "evalpub": phase_evalpub, "evalmodel": phase_evalmodel}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", required=True, choices=sorted(PHASES))
    p.add_argument("--run-name", default="main")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--save-freq", type=int, default=2500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--calib-steps", type=int, default=150)
    p.add_argument("--n-episodes", type=int, default=10)
    p.add_argument("--batch-size-eval", type=int, default=10)
    p.add_argument("--budget-hours", type=float, default=2.5)
    p.add_argument("--publish-uri", default="")
    p.add_argument("--policy", default="", help="hub id, local path, or s3:// prefix")
    p.add_argument("--seeds", default="", help="comma-separated, e.g. 1000,2000,3000")
    p.add_argument("--nas-list", default="", help="comma-separated n_action_steps, or 'default'")
    p.add_argument("--label", default="eval")
    p.add_argument("--probe-checkpoints", default="", help="label=s3uri,label=s3uri")
    p.add_argument("--probe-frames", type=int, default=256)
    p.add_argument("--probe-seed", type=int, default=7)
    p.add_argument("--train-extra", default="",
                   help="extra lerobot-train flags, e.g. \"--num_workers=8\"")
    p.add_argument("--skip-install", action="store_true")
    a = p.parse_args()

    started = time.time()
    print(f"=== sm_entry phase={a.phase} started ===", flush=True)
    run("nvidia-smi", check=False)
    link_content()
    if not a.skip_install:
        apt_deps()
        install_lerobot()
    configure_libero()
    write_env_json()

    PHASES[a.phase](a)
    print(f"=== sm_entry phase={a.phase} finished in {time.time() - started:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
