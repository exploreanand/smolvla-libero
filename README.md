# SmolVLA on LIBERO-Spatial: reproduction, training run, and the cost of open-loop action chunks

A small, fully reproducible vision-language-action study on LIBERO-Spatial, built on
[LeRobot](https://github.com/huggingface/lerobot) and
[SmolVLA](https://huggingface.co/blog/smolvla). Three things are in here:

1. **A reproduction** of the published `HuggingFaceVLA/smolvla_libero` checkpoint —
   **69.3% over 300 episodes** (3 seeds x 100).
2. **Our own SmolVLA**, trained for 3.5 h on one L40S — **77.0% over 300 episodes**, which beats the
   published checkpoint by **+7.7 points** on a pre-specified paired test (p=0.015), at **74% of the
   parameters** and **1.53x faster inference**. The comparison is confounded four ways; see below.
3. **An ablation on the action-chunk execution horizon** — the headline finding below.

Every number here is as measured. Where a figure turned out to be a lucky draw, the correction is
stated next to it rather than the figure quietly replaced. No seed or episode was chosen after
seeing a result.

## The headline: accuracy vs inference compute

SmolVLA predicts a **chunk of 50 actions** from one observation. `n_action_steps` controls how many
of those are actually executed open-loop before the policy looks at the world again and re-plans.
It costs nothing to change — it is an inference-time knob on the same weights — and it buys a large
amount of wall-clock time.

| `n_action_steps` | Policy calls | Success (100 episodes) | 95% CI | Eval wall time | Speedup |
|---|---|---|---|---|---|
| **1** (closed loop) | every step | **72.0%** | [62.5, 79.9] | 2030 s | 1.0x |
| 10 | every 10th step | 54.0% | [44.3, 63.4] | 579 s | **3.5x** |
| 50 (full chunk) | every 50th step | 46.0% | [36.6, 55.7] | 458 s | **4.4x** |

![Accuracy vs inference compute](results/figures/tradeoff.svg)

All three ran back-to-back in one `ml.g5.2xlarge` job (NVIDIA A10G), so the speedups come from
identical hardware. Success rates are hardware-independent — deterministic simulator, fixed scenes,
seeded sampling — but wall-clock times are not, so **eval-time comparisons in this project are only
made within the same GPU type**, and every table in
[`results/RESULTS.md`](results/RESULTS.md) names the GPU it ran on.

**A 3.5x speedup costs 18 points of success; 4.4x costs 26.** Both drops are statistically
significant under a paired McNemar test (p=0.0014 and p=0.0001, Bonferroni-corrected
α=0.0167). Going from 10 to 50 buys only a further 1.25x and its 8-point drop is **not**
significant (p=0.30).

So on LIBERO-Spatial this checkpoint is strongly **closed-loop dependent**: the chunk is a good
*plan* but a poor *commitment*. Re-planning every step is what the published 72% actually depends
on, and any deployment that cannot afford a policy call per control step should expect to lose
roughly a fifth of its success rate — not a few points.

Worth being precise about the mechanism, because the obvious explanation is wrong. One might
assume the published checkpoint was "trained for `n_action_steps=1`" and that longer horizons are
therefore off-distribution. It wasn't: `n_action_steps` **never touches training**. In
`modeling_smolvla.py` it appears only in the action-queue path used by `select_action` (L175,
L281-283), while `action_delta_indices` is `range(chunk_size)` — the loss supervises **all 50**
chunk indices equally, whatever `n_action_steps` is set to. Both checkpoints in this repo were
trained identically in that respect; the setting is an inference-time knob on finished weights.

So the 26-point drop is not an objective mismatch, it is **compounding open-loop error**. Each
individual action in the chunk is well supervised, but at `n_action_steps=50` indices 1-49 execute
against a world that has drifted from the single observation they were planned from, and nothing
corrects it. At `n_action_steps=1` only index 0 ever executes, always against a fresh observation.
What the ablation measures is the value of feedback, not of training.

That distinction is what makes the result actionable: the fix is not retraining at a longer horizon
but giving the policy a way to notice drift — see Next steps.

## Results

Full tables, per-task breakdowns, paired tests and the noise floor: **[`results/RESULTS.md`](results/RESULTS.md)**.

### Baseline reproduction

| Seed | Success | 95% CI |
|---|---|---|
| 1000 | 72.0% | [62.5, 79.9] |
| 2000 | 66.0% | [56.3, 74.5] |
| 3000 | 70.0% | [60.4, 78.1] |
| **pooled (300 ep)** | **69.3%** | **[63.9, 74.3]** |

### Our model

| Seed | Ours | Published | GPU (ours) |
|---|---|---|---|
| 1000 | 74.0% | 72.0% | A10G |
| 2000 | 75.0% | 66.0% | L40S |
| 3000 | 82.0% | 70.0% | L40S |
| **pooled (300 ep)** | **77.0%** | **69.3%** | mixed |

**Pre-specified primary test:** paired McNemar's exact on 300 paired episodes — ours-only 53,
published-only 30, **p = 0.01523**, α=0.05, **significant**, **+7.7 points**.

Two things to be honest about. First, **no single seed is significant on its own** (p = 0.84, 0.16,
0.029); the result rests on the pooled sample, which is exactly why pooling was fixed in advance.
Second, the comparison is **confounded four ways** — the models differ in depth (16 vs 32 layers),
expert width (0.75 vs 0.5×d), initialisation and training budget. The claim is therefore
**comparable-or-better accuracy at 74% of the parameters and 1.53× faster inference on the same
GPU**, *not* evidence that depth doesn't matter. Our configuration is the one from the SmolVLA
paper (N = L/2 layer skipping, §3.1) and matches the official `lerobot/smolvla_base`; the published
LIBERO checkpoint is the one that departs from it.

**Our model's own ablation behaves differently from the published checkpoint** (L40S, seed 1000):

| nas=1 → nas=10 | Published | Ours |
|---|---|---|
| Change in success | **−18.0 points** | +9.0 points |
| Paired p | **0.0014 (significant)** | 0.175 (not significant) |
| Speedup | 3.63× | 2.91× |

The +9 points is **not** significant, so we don't claim ours is more *accurate* at a 10-step
horizon. What the data supports is the cost comparison: **the published checkpoint pays 18 points
for a 10-step open-loop horizon and ours pays nothing measurable.** The accuracy/compute trade-off
is a property of the checkpoint, not of chunk execution itself.

### Training

![Training loss](results/figures/loss_curve.svg)

23,400 steps, batch 64, ~5.5 epochs of `lerobot/libero`, 3.5 h on one L40S, with the vision encoder
frozen and `train_expert_only=true` so 99.9M of 450M parameters receive gradients. Loss falls from
2.109 to **0.272** (-81.5%) and flattens after about step 18,000.

Measured from the log, the run was properly GPU-bound: `data_s` is **0.57%** of step time and
`updt_s` **98.5%**, at 1.898 step/s. It used only **12.19 GB of the L40S's 46 GB**, so batch 64 was
conservative and a larger batch was available — see Limitations.

### Inference cost: comparable accuracy at half the depth

Our model turned out to be **half the depth** of the published checkpoint (16 VLM text layers
against 32) at 74% of the parameters, because LeRobot's current defaults differ from whatever built
the published checkpoint. Accidental, but it makes the interesting measurement available — and the
1.5x per-episode gap it produced had to be explained before it could be reported:

| | Published | Ours |
|---|---|---|
| VLM text / expert layers | 32 / 32 | **16 / 16** |
| Total parameters | 604.9M | **450.0M** (74%) |
| Per-policy-call cost (A10G, nas=1) | 129.56 ms | **84.93 ms** (1.53x faster) |
| Total env steps over 100 episodes | 15,301 | 15,465 (1% *more*) |

Two confounders ruled out first. `eval_s` — `lerobot-eval`'s own timer — differs from our outer
wall clock by only 34-48 s in every condition, so no model download sits inside the measured
window. And episode lengths, parsed from each rollout mp4's `mvhd` atom, show ours running 1% *more*
environment steps, so finishing tasks faster explains none of it. What remains is per-call cost, and
halved depth accounts for it directly.

### Rollouts

Our model, `n_action_steps=1`, seed 1000. Left: a clean pick-and-place. Right: a failure on
task 1, where the grasp catches the wrong object and the episode runs to the 280-step limit without
recovering — the absence of any retry behaviour described in
[`results/failure_analysis.md`](results/failure_analysis.md).

| Success (task 0) | Failure (task 1) |
|---|---|
| ![success](results/gifs/oursL40S_nas1_seed1000_task0_ep0_SUCCESS.gif) | ![failure](results/gifs/oursL40S_nas1_seed1000_task1_ep3_FAIL.gif) |

More rollouts in [`results/videos/`](results/videos) and [`results/gifs/`](results/gifs).

## Why the tests are paired

Every evaluation here runs with `--env.init_states=true` and the same episode indices, and in
`lerobot/sim/integrations/libero.py` (commit `56d1c5b`) the initial scene is selected by
`episode_index` alone:

```python
211:  self.init_state_id = self.episode_index      # tie each sub-env to a fixed init state
378:  self._env.seed(seed)
381:  self._env.set_init_state(self._init_states[self.init_state_id % len(self._init_states)])
```

`seed()` is applied *before* `set_init_state`, which overwrites the entire simulator state, so the
seed cannot influence the starting scene — it only moves the policy's flow-matching sampling.
Episode *i* of task *t* is therefore **the same scene in every condition**, outcomes are paired, and
McNemar's exact test on the discordant pairs is both the correct test and a far more powerful one
than comparing two independent Wilson intervals.

That same property gives a **noise floor**: re-running an identical configuration at a different
seed disagrees on **22-36 of 100 episodes**. Any claim about *which* episodes succeed has to clear
that bar, and we withdrew one claim that did not (see RESULTS.md §2).

The primary comparison was **pre-specified before the data existed**: ours vs published at nas=1,
pooled over seeds 1000/2000/3000 (300 paired episodes), McNemar exact, α=0.05, one planned test —
fixed at 19:13:04 on 2026-12-06 while both evaluation jobs were still mid-run and no nas=1 number
had been produced. `PROGRESS.md` records that timestamp alongside the check that no such result
existed yet. Seed 1000 alone is reported as secondary; nas=10 and nas=50 comparisons are labelled
exploratory. The point of fixing it in advance is that a 12-point gap can be found significant or
not depending on which slice you pick after looking, and pre-specifying removes that freedom.

## Reproducing this

### Evaluation

```bash
lerobot-eval \
  --policy.path=HuggingFaceVLA/smolvla_libero \
  --env.type=libero --env.task=libero_spatial \
  --eval.n_episodes=10 --eval.batch_size=10 \
  --env.init_states=true --seed=1000 \
  --policy.n_action_steps=1            # the ablation knob: 1, 10 or 50
```

10 tasks x 10 episodes = 100 episodes. `lerobot-eval` reports a 95% Wilson interval in
`pc_success_ci95`.

### Training

```bash
lerobot-train \
  --policy.type=smolvla --dataset.repo_id=lerobot/libero \
  --env.type=libero --env.task=libero_spatial \
  --steps=23400 --batch_size=64 --num_workers=8 \
  --save_freq=2600 --seed=1000 \
  --dataset.video_backend=pyav --trackio.enable=false
```

### On AWS, the way this project actually ran

Everything ran as SageMaker **training jobs**, driven from the laptop by `aws/sm_launch.py`. There
was no SSH and no notebook: a job is submitted, logs stream to CloudWatch, and results land in S3.

```bash
aws/sm_launch.py bootstrap                      # S3 bucket + IAM role
aws/sm_launch.py upload                         # sync remote/ to s3://<bucket>/code/
aws/sm_launch.py launch --phase calibtrain --run-name main \
    --budget-hours 3.5 --batch-size 64 --train-extra=--num_workers=8
aws/sm_launch.py launch --phase evalpub         # baseline + ablation, one g5 job
aws/sm_launch.py status; aws/sm_launch.py logs --job <name>; aws/sm_launch.py fetch
```

| Script | Role |
|---|---|
| `aws/sm_launch.py` | Local driver: bootstrap, upload, launch, status, logs, fetch, cooldown |
| `remote/sm_entry.py` | In-container entrypoint, dispatched by `--phase` |
| `remote/train_supervisor.py` | Runs `lerobot-train`, resumes from the newest checkpoint after a restart |
| `remote/loss_probe.py` | Compares two checkpoints on identical frames with identical noise |
| `aws/analyze.py` | Wilson intervals + paired McNemar + Bonferroni |

Two details that made the difference:

- **`CheckpointConfig.S3Uri`** continuously syncs `/opt/ml/checkpoints` to S3, so a dead job loses
  at most one save interval. The supervisor resumes from the newest complete checkpoint.
- **Results are published before evaluation.** The final `pretrained_model/` goes to S3 the moment
  training ends, and evaluation failure is non-fatal, so a rendering problem cannot cost a
  3.5 h training run.

## Limitations

- **Simulation only.** LIBERO in MuJoCo. Nothing here says anything about a real robot.
- **One suite, 10 tasks.** LIBERO-Spatial only; LIBERO-Object/Goal/Long are untouched.
- **Short training budget.** 3.5 h on one L40S, 23,400 steps, ~5.5 epochs, with only the action
  expert training (22% of parameters). The published checkpoint's budget is unknown — its
  `train_config.json` is not in the repo — so the comparison bounds nothing.
- **The training run left throughput unused.** Measured from the log, `data_s` is 0.57% of step
  time and `updt_s` 98.5%, so the run was properly GPU-bound — but it held only **12.19 GB of the
  L40S's 46 GB**. Batch 64 was chosen from a calibration run and never revisited; roughly 3x the
  batch would have fit, so this run is not a statement about what 3.5 h of L40S time can do.
- **Loss had largely flattened.** The curve is monotone to 0.272 but moves little after step
  ~18,000, so more steps at this batch size and learning-rate schedule would likely have returned
  little. The useful lever here was batch size, not wall time.
- **Not an apples-to-apples model comparison — the two models are not the same size.** Read from
  the checkpoints' own safetensors headers: the published model has **32** VLM text layers and
  **32** expert layers (604.9M params); ours has **16** and **16** (450.0M, 74%). Our run used
  LeRobot 0.7.1's defaults (`num_vlm_layers=16`, `expert_width_multiplier=0.75`) while the
  published checkpoint used `0` and `0.5`, and `smolvlm_with_expert.py` L106-116 truncates the VLM
  text stack whenever that value is positive. **This was not a designed efficiency experiment** —
  the library defaults had drifted and I did not check before launching. Our run also starts from
  the raw VLM rather than a pretrained SmolVLA base, and uses the `Video-Instruct` backbone
  variant.
- **100 episodes is a wide instrument.** A 100-episode condition carries a CI about ±9 points
  wide, and two identical runs disagree on 22-36 episodes. Differences of under ~10 points are not
  resolvable here, which is exactly why the paired test is the primary one.
- **The ablation is inference-time only.** See the caveat under the headline: it does not show what
  a policy *trained* at a longer horizon would do.

## Next steps

Three directions this sets up directly. The first is the experiment this project *should* have run
and didn't.

**A controlled depth ablation — the missing control.** Our model reached 77.0% against the published
checkpoint's 69.3% at half the depth, but four things differ at once (depth, expert width,
initialisation, training budget), so that result cannot attribute anything to depth. The clean
version is cheap and well defined: **the same recipe and the same step budget, `num_vlm_layers` 16
against 32**, everything else held fixed, evaluated with this repo's protocol and paired McNemar on
identical scenes. At the measured 1.898 step/s that is about 3.5 h per arm on one L40S, so roughly
7 h and about $20 of SageMaker time for both. It would answer whether the paper's N = L/2 choice is
costing accuracy on LIBERO-Spatial, and would also establish whether the *interesting* result here —
that our model tolerates a 10-step open-loop horizon while the published checkpoint does not — comes
from depth or from one of the other three differences. The ablation should also report inference
cost per policy call, since that is the whole point of layer skipping. Given a run-to-run floor of
22-36 discordant episodes per 100, each arm needs 300 episodes rather than 100 to resolve
differences near 5 points.

**One policy, two embodiments with different action dimensions.** Worth correcting a common
assumption first, because I had it wrong until I read the code: SmolVLA is *already* dimension-
agnostic. `prepare_action` zero-pads every action vector to `max_action_dim` (32 by default) and
`prepare_state` pads state to `max_state_dim`, while the loss is sliced back to the real action
width so padded slots contribute nothing
(`modeling_smolvla.py` L325, L461-471; `configuration_smolvla.py` L41-42). A 7-DoF arm and a 14-DoF
bimanual platform can therefore share one checkpoint today, with no architectural change.

The actual gap is **what those shared slots mean**. Padding makes slot *k* of robot A and slot *k*
of robot B share the same row of `action_in_proj` and `action_out_proj` — an alignment that is
simply whatever order each dataset happens to list its joints in. And there is **no embodiment
conditioning anywhere** in the policy: the prefix is images, language and state, with no robot
identity token (`grep -i embodiment` over `modeling_smolvla.py` and
`configuration_smolvla.py` returns nothing). So a multi-embodiment model has to infer which body it
is driving from pixels alone, while one set of output weights is overloaded with two meanings.

The experiment that follows is therefore not "make it support different action sizes" but: add
explicit embodiment conditioning — a robot-identity token in the prefix, and/or per-embodiment
in/out projections over a shared latent action space — and measure it against plain padding on
mixed-embodiment data. That isolates whether cross-embodiment data transfers or merely averages,
which padding alone cannot tell you.

**A future-prediction objective alongside the action loss.** The ablation above is really a
statement about error accumulation: the policy cannot tell that its open-loop plan has drifted,
because nothing in training asks it to predict what the world will look like. Adding a world-model
head that predicts the next observation latent from the current one and the action chunk gives a
training signal for exactly that, and — more usefully — a **run-time** signal: a large
prediction/observation mismatch is a cheap trigger to re-plan. That turns `n_action_steps` from a
fixed knob into an adaptive one, which is the natural fix for the trade-off this project measured.

## Layout

```
aws/            local driver, calibration parser, significance tests
remote/         container entrypoint, training supervisor, loss probe
results/        RESULTS.md, eval_info.json per condition, stats, videos, gifs
models/         final pretrained_model/ (kept local, not in git: ~0.9 GB)
PROGRESS.md     running log, newest entry at the bottom
AWS-SAGEMAKER.md  the compute setup this actually ran on
```
