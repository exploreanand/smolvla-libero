# AWS SageMaker plan (replaces the EC2 parts of AWS.md)

EC2 GPU quota on this account is **0** in every region checked (us-east-1, us-east-2, us-west-2,
ap-south-1), so `AWS.md`'s `run-instances` path is blocked pending a support ticket. SageMaker
quotas are **separate and non-zero**, so the project runs there instead.

**This file overrides the "Launch", "Set up the instance" and "Running jobs" sections of `AWS.md`
and every `ssh`/`scp`/`run-instances` command in it.** Everything else still applies unchanged: the
goal, the honesty rule, the evaluation protocol, the content of phases P2-P7, "Ask the user before",
and the deliverables. The compute changes; the experiment does not.

## Account facts (verified 2026-12-06)

| Item | Value |
|---|---|
| Profile / account | `<AWS_PROFILE>` / `<AWS_ACCOUNT_ID>` (SSO, AdministratorAccess) |
| Region | `us-east-1` |
| Existing S3 buckets | `<unrelated-bucket>` — **terraform state, never touch** |
| SageMaker execution role | none exists; must be created |
| Local tooling | aws-cli 2.39.3 + `.venv-aws/` (boto3, sagemaker SDK) |

### Quotas that matter (us-east-1)

| Quota | Value |
|---|---|
| `ml.g6e.2xlarge for training job usage` | 1.0 |
| `ml.g6e.2xlarge for training warm pool usage` | 1.0 |
| `ml.g5.2xlarge for training job usage` | 1.0 |
| `ml.g6e.2xlarge for notebook instance usage` | 0.0 |
| EC2 `Running On-Demand G and VT` (`L-DB2E81BA`) | 0.0 |

A quota of 1.0 means **one concurrent job per instance type**. Training (g6e) and the P4b
evaluations (g5) therefore run as two concurrent jobs on different instance types.

## Budget (replaces AWS.md section 2)

Verified from the AWS Pricing API on 2026-12-06, not from memory:

| Instance | GPU | SageMaker training | EC2 on-demand | Premium |
|---|---|---|---|---|
| `ml.g6e.2xlarge` | L40S 48 GB | **$2.80/h** | $2.24/h | +25% |
| `ml.g5.2xlarge` | A10G 24 GB | **$1.515/h** | $1.21/h | +25% |

- Hard cap for this project: **$40** of the ~$80 credit. Cost alert at **$25**.
- `USE1-TrainWarmPool:ml.g6e.2xlarge` also bills **$2.80/h** — an idle warm pool costs exactly as
  much as a running one. `KeepAlivePeriodInSeconds` is capped at **3600** by the API; use **1200**
  between back-to-back phases and set it to 0 as soon as the last g6e job is launched.
- Track spend from `describe-training-job → BillableTimeInSeconds`, which is authoritative, rather
  than from wall-clock. Log a running total in `PROGRESS.md`.

Planned envelope (~$16, well inside the cap):

| Job | Instance | Est. time | Est. cost |
|---|---|---|---|
| `smoke` (P2) | g5.2xlarge | 0.3 h | $0.45 |
| `calib` (P3) | g6e.2xlarge | 0.3 h | $0.85 |
| `main` (P4 + P5) | g6e.2xlarge | 3.2 h | $8.95 |
| `evalpub` (P4b) | g5.2xlarge | 3.0 h | $4.55 |
| warm-pool idle | g6e.2xlarge | 0.2 h | $0.55 |

## Why training jobs and not Studio

Studio JupyterLab on `ml.g6e.2xlarge` has quota 1.0 and would resemble `AWS.md`'s SSH+tmux design
most closely, but its terminal is browser-only — driving it means screenshot automation, which is
what we rejected for Colab. Training jobs are fully CLI-drivable (`create-training-job`, CloudWatch
logs, S3 artifacts), so that is the path.

### Consequences to accept honestly

- **Jobs are batch, not interactive.** A failed `pip install` costs a full container start cycle,
  not a one-line retry.
- **No interactive debugging on the instance.** `sagemaker-ssh-helper` (SSM-based) could give a
  shell but adds dependencies and IAM scope; not used unless we get stuck.
- **Warm pools reuse the instance, not the container filesystem.** Each job runs a fresh container
  and reinstalls LeRobot. What survives is `/opt/ml/sagemaker/warmpoolcache`, so pointing
  `PIP_CACHE_DIR` and `HF_HOME` there means the second and later jobs skip re-downloading wheels,
  the SmolVLA weights and the LIBERO dataset — which is the bulk of the startup cost.

## S0: Prerequisites (ask the user before the role, bucket and budget)

1. Local tooling venv `.venv-aws/` (boto3 + sagemaker SDK), gitignored. **Done.**
2. **S3 bucket** `s3://smolvla-libero-<AWS_ACCOUNT_ID>` in us-east-1 (default encryption, block all
   public access). Layout:
   - `code/` — the packaged `remote/` directory
   - `checkpoints/<run>/` — synced from `/opt/ml/checkpoints` during training
   - `output/<job>/` — SageMaker job artifacts (model, videos, eval JSON)
3. **IAM role** `smolvla-sagemaker-role`, trust policy `sagemaker.amazonaws.com`, with:
   - `AmazonSageMakerFullAccess` (managed)
   - an inline policy granting `s3:GetObject/PutObject/ListBucket` on that one bucket only
4. **AWS Budgets** cost alert at $25 to the account email (per `AWS.md` section 2).
5. Container image (resolved from ECR, newest py312 build):
   `763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-training:2.9.0-gpu-py312-cu130-ubuntu22.04-sagemaker-v2.2`
   Chosen over the newest `2.10.0-...-py313` because LIBERO/robosuite wheels are not reliably
   available for Python 3.13, and `AWS.md` already asked for a Python 3.12 environment.

## Container contract

`remote/sm_entry.py` is the job entrypoint, dispatched by a `--phase` argument. It reproduces the
`/content` layout the other `remote/*.py` helpers assume, so `train_supervisor.py` and `status.py`
work unchanged:

| SageMaker path | Role | Mapped to |
|---|---|---|
| `/opt/ml/input/data/code/` | the uploaded `remote/` | symlinked as `/content/remote` |
| `/opt/ml/checkpoints/` | continuously synced to S3 **during** the job | symlinked as `/content/runs` |
| `/opt/ml/model/` | tarred to S3 at job end | final `pretrained_model/` |
| `/opt/ml/output/data/` | tarred to S3 at job end | eval JSON, rollout videos |
| `/opt/ml/sagemaker/warmpoolcache/` | survives between warm-pool jobs | `PIP_CACHE_DIR`, `HF_HOME` |

### Durability

`CheckpointConfig.S3Uri` syncs `/opt/ml/checkpoints` to S3 while the job runs, and SageMaker
repopulates it before the container starts on a relaunch. The supervisor then resumes from the
newest *finished* local checkpoint. This replaces both the Drive mirroring of `CLAUDE.md` and the
EBS assumption of `AWS.md`, and is strictly better than either: it survives the instance, not just
the process.

The supervisor is run with `--local-root /opt/ml/checkpoints --no-drive`. Its `point_last_at` now
handles `checkpoints/last` coming back from S3 as a **real directory** rather than a symlink, which
is what the checkpoint sync produces; without that, a resume would fail.

As in `CLAUDE.md`: LeRobot takes the saved config on resume and ignores CLI changes to steps or
batch size, so changing those needs a new run name.

### Rendering: evaluation-only, never a blocker for training

MuJoCo rendering is needed to roll out LIBERO episodes. **Training does not render** — it reads
recorded video from the dataset — so a rendering failure must never hold up P4.

`sm_entry.py` resolves the backend once per job and records it to `render_backend.json`:

1. Look for `libEGL_nvidia` (via `ldconfig -p` and the usual lib dirs).
2. Functionally test an offscreen 64x64 render with `MUJOCO_GL=egl`.
3. On failure, install `libosmesa6` and retry with `MUJOCO_GL=osmesa` (software rendering: correct
   but slower).
4. If the job is a training phase, carry on regardless and just note the backend.

**If evaluations end up on osmesa, say so in `RESULTS.md`** — it affects evaluation wall time, not
success rates.

## Phases

P0/P1 of `CLAUDE.md` are replaced by S0 above. P2-P7 keep their content and their pass conditions;
only the mechanics change.

### Job `smoke` — P2 (`ml.g5.2xlarge`, short)

Deliberately small and on the cheaper instance, because its only job is to prove rendering and
policy I/O. Runs **concurrently** with `calib` (different instance type, different quota).

1. Resolve the render backend as above.
2. `lerobot-eval --help`; record the real flag names for this LeRobot version, including the
   video-saving option, plus the published checkpoint's own `n_action_steps` and `chunk_size`.
3. `lerobot-eval` on `HuggingFaceVLA/smolvla_libero`, `libero_spatial`,
   `--env.task_ids=[0] --eval.n_episodes=1 --eval.batch_size=1`.

Pass condition unchanged: it finishes, reports a success value, and a rollout video exists.
A failure here blocks **evaluations only** (P4b, P5), not training.

### Job `calib` — P3 (`ml.g6e.2xlarge`, `KeepAlivePeriodInSeconds=1200`)

150 steps via `train_supervisor.py --run-name calib --save-freq 100000 --no-drive`, batch 64
(fall back to 32 on OOM — the L40S has 48 GB, so 64 should hold). Measure steady-state s/step
ignoring the first ~50 steps, then compute `MAIN_STEPS = floor(2.5 h / s_per_step)` rounded down to
a multiple of `SAVE_FREQ`, and `SAVE_FREQ` ≈ 20-25 min of steps. The warm pool means `main` starts
on the same instance with the pip and HF caches already populated.

### Job `main` — P4 training + P5 final evaluation (`ml.g6e.2xlarge`)

- `train_supervisor.py --run-name main --steps MAIN_STEPS --save-freq SAVE_FREQ --batch-size <B>
  --no-drive --local-root /opt/ml/checkpoints`, default `--init vlm`.
- `MaxRuntimeInSeconds` = the 2.5 h budget plus ~40 min of headroom for install and eval.
- The job then evaluates `checkpoints/last/pretrained_model` with the standard protocol at its
  default `n_action_steps`, so P5 needs no extra container start.
- **Resume after a failure:** relaunch with the same `--run-name` and the same
  `CheckpointConfig.S3Uri`.

### Job `evalpub` — P4b baseline + ablation (`ml.g5.2xlarge`, concurrent with `main`)

**All four evaluations run inside this one job**, sequentially, on `HuggingFaceVLA/smolvla_libero`:

- the checkpoint's default `n_action_steps` — the reproduction baseline
- `--policy.n_action_steps=1`, `=10`, `=50` — the ablation (reuse the default run if it equals one)

`AWS.md`'s "pause if it slows training by >25%" rule does not apply: separate instances, so there is
no contention to measure.

### P6 Report / P7 Cleanup

Deliverables and `RESULTS.md`/`README.md` contents are unchanged from `CLAUDE.md`. `RESULTS.md`
additionally notes the render backend if it was osmesa.

Fetch results with `aws s3 cp --recursive` from `output/<job>/` instead of `scp`: evaluation folders
and `videos/*.mp4` into `results/`, the final `pretrained_model/` into
`models/smolvla_libero_main/`.

Cleanup replaces "terminate the instance":

1. Confirm every deliverable is on the Mac.
2. `aws sagemaker list-training-jobs --status-equals InProgress` must be empty; stop any stragglers
   with `stop-training-job`.
3. **Release the warm pool** — `update-training-job --resource-config KeepAlivePeriodInSeconds=0`
   on any job still holding one. An idle warm pool bills at $2.80/h and is the single most likely
   way to waste money on this plan.
4. Ask the user before deleting the S3 bucket; checkpoints and videos live there.
5. Record total `BillableTimeInSeconds` x price in `PROGRESS.md`.

## Time-box

**If main training is not running by 15:45 IST, stop and tell the user.**

## Ask the user before

Inherited from `CLAUDE.md`, plus:

- creating the IAM role, the S3 bucket or the Budgets alert
- launching any training job (state instance type, phase, estimated runtime and cost)
- using any instance type other than `ml.g6e.2xlarge` and `ml.g5.2xlarge`
- deleting the S3 bucket
- going over $40 of spend or about 7 hours of wall clock
