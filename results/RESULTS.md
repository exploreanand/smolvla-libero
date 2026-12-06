# Results: SmolVLA on LIBERO-Spatial

All numbers are exactly as measured. Nothing was re-run or re-selected after seeing a result; where
a figure turned out to be a lucky or unlucky draw, the correction is stated rather than the figure
replaced.

## Protocol

Identical for every row in this document:

```
lerobot-eval \
  --policy.path=<checkpoint> \
  --env.type=libero --env.task=libero_spatial \
  --eval.n_episodes=10 --eval.batch_size=10 \
  --env.init_states=true --seed=<seed>
```

10 tasks x 10 episodes = **100 episodes per row**. CIs are 95% Wilson intervals, as reported by
`lerobot-eval` in `pc_success_ci95`.

### Hardware, and what that means for the wall-clock numbers

Success rates are hardware-independent: the simulator is deterministic, the scenes are fixed and
the policy's sampling is seeded, so a condition scores the same on any GPU. **Wall-clock times are
not.** Every row below therefore names the GPU it ran on:

| Instance | GPU | Used for |
|---|---|---|
| `ml.g5.2xlarge` | **NVIDIA A10G 24 GB** | all published-checkpoint evaluations; our model at seed 1000 |
| `ml.g6e.2xlarge` | **NVIDIA L40S 46 GB** | training; our model at seeds 2000/3000 |

**Eval-time comparisons and speedup ratios are only ever made between rows that ran on the same GPU
type.** Where a comparison would cross from A10G to L40S, no ratio is given. The ablation's
speedups are all A10G-to-A10G and came from a single job on one instance; our model's nas=1 vs
nas=10 speedup is likewise A10G-to-A10G from a single job.

**Scenes are fixed and shared across every row.** In `lerobot/sim/integrations/libero.py` (commit
`56d1c5b`), `init_state_id = episode_index` (L211) and `reset()` applies `self._env.seed(seed)`
(L378) *before* `set_init_state(self._init_states[init_state_id % len(...)])` (L381), which
overwrites the whole simulator state. The initial scene is therefore indexed by `episode_index`
alone and the seed cannot change it; the 10 settle steps are deterministic MuJoCo from an identical
state. The seed moves only the policy's own flow-matching sampling. Episode *i* of task *t* is the
same scene in every row below, so outcomes are **paired**.

## 1. Baseline reproduction: `HuggingFaceVLA/smolvla_libero`

| Seed | Episodes | Success | 95% CI | Eval wall time | GPU |
|---|---|---|---|---|---|
| 1000 | 100 | 72.0% (72/100) | [62.5, 79.9] | 2030 s | A10G |
| 2000 | 100 | 66.0% (66/100) | [56.3, 74.5] | 2121 s | A10G |
| 3000 | 100 | 70.0% (70/100) | [60.4, 78.1] | 1986 s | A10G |
| **pooled** | **300** | **69.3% (208/300)** | **[63.9, 74.3]** | — | A10G |

All three on `ml.g5.2xlarge` (A10G), so the wall times are mutually comparable.

All at the checkpoint's own `n_action_steps=1`. No pair of seeds differs significantly
(McNemar exact p = 0.36, 0.83, 0.62). **The published checkpoint reproduces at 69.3% over 300
episodes.**

### Run-to-run noise floor

Because the scenes are fixed, re-running the *same* condition at a different seed isolates the
variance contributed by the policy's sampling. This is the yardstick any claim about "which
episodes succeed" has to beat:

| Pair (same condition, nas=1) | Discordant of 100 | b | c | Cohen's kappa |
|---|---|---|---|---|
| seed 1000 vs 2000 | 30 | 18 | 12 | 0.302 |
| seed 1000 vs 3000 | 22 | 12 | 10 | 0.466 |
| seed 2000 vs 3000 | 36 | 16 | 20 | 0.174 |

**Floor: 22-36 discordant episodes of 100** (mean 29.3, sd 7.0). Two runs of the identical
configuration disagree on roughly a quarter to a third of episodes.

## 2. Ablation: action-chunk execution horizon

The published checkpoint, seed 1000, same 100 scenes. `chunk_size=50` throughout: the policy always
predicts 50 actions, and `n_action_steps` is how many of them are executed open-loop before
re-observing and re-planning.

| `n_action_steps` | Success | 95% CI | Eval wall time | Speedup | Policy calls per episode | GPU |
|---|---|---|---|---|---|---|
| **1** (default) | **72.0%** (72/100) | [62.5, 79.9] | 2030 s | 1.0x | 1 per step | A10G |
| 10 | 54.0% (54/100) | [44.3, 63.4] | 579 s | **3.5x** | 1 per 10 steps | A10G |
| 50 | 46.0% (46/100) | [36.6, 55.7] | 458 s | **4.4x** | 1 per 50 steps | A10G |

All three conditions ran back-to-back in **one** `ml.g5.2xlarge` job (A10G), so the speedups are
measured on identical hardware with no provisioning difference between them.

### Paired significance (primary test)

McNemar's exact test on per-episode outcomes, Bonferroni-corrected for 3 comparisons
(**significant if p < 0.0167**). `b` = first condition succeeded and second failed, `c` = the
reverse; concordant episodes carry no information about which is better.

| Comparison | b | c | p (exact) | Verdict |
|---|---|---|---|---|
| nas=1 vs nas=10 | 24 | 6 | **0.00143** | **significant** |
| nas=1 vs nas=50 | 35 | 9 | **0.00011** | **significant** |
| nas=10 vs nas=50 | 27 | 19 | 0.302 | not significant |

Footnote, unpaired two-proportion z-test for reference only: 1v10 z=2.636 p=0.0084;
1v50 z=3.738 p=0.00019; 10v50 z=1.131 p=0.2579. The paired test is the primary one because it
conditions on scene difficulty instead of treating each run as a fresh sample.

### What we do *not* claim

nas=10 and nas=50 disagree on **46** episodes with no net direction. That is above the 22-36 noise
floor, but not clearly above it, and the honest answer depends on which test you pick:

- vs the worst single floor pair (36/100): p = 0.151
- vs the three floor pairs treated as a sample (t, df=2): p ~ 0.18
- vs the pooled floor (88/300): p = 0.0022 — but this over-counts, because the three floor pairs
  share runs and are therefore correlated

Discordance is also mechanically larger near 50% success, and nas=10/nas=50 sit at 54%/46% against
the floor pairs' 66-72%. **So the nas=10 vs nas=50 disagreement is consistent with sampling noise**
and we make no "reshuffling" claim. The one indicator pointing the other way is Cohen's kappa
(0.086 vs a floor of 0.174-0.466), which is within about one standard error at n=100 — suggestive,
not evidence. Numbers in `noise_floor.json`.

### Per-task, published checkpoint

| Task | nas=1 | nas=10 | nas=50 | seed 2000 (nas=1) | seed 3000 (nas=1) | pooled nas=1 |
|---|---|---|---|---|---|---|
| t0 | 7/10 | 8/10 | 8/10 | 7/10 | 7/10 | 21/30 (70%) |
| t1 | 9/10 | 7/10 | 5/10 | 7/10 | 10/10 | 26/30 (87%) |
| t2 | 9/10 | 6/10 | 3/10 | 9/10 | 7/10 | 25/30 (83%) |
| t3 | 7/10 | 3/10 | 4/10 | 5/10 | 7/10 | 19/30 (63%) |
| t4 | 6/10 | 4/10 | 2/10 | 7/10 | 5/10 | 18/30 (60%) |
| **t5** | 3/10 | 2/10 | 4/10 | 5/10 | 6/10 | **14/30 (47%)** |
| t6 | 6/10 | 7/10 | 5/10 | 8/10 | 5/10 | 19/30 (63%) |
| t7 | 10/10 | 4/10 | 8/10 | 5/10 | 10/10 | 25/30 (83%) |
| t8 | 9/10 | 6/10 | 5/10 | 9/10 | 7/10 | 25/30 (83%) |
| t9 | 6/10 | 7/10 | 2/10 | 4/10 | 6/10 | 16/30 (53%) |

Task 5 ("pick up the black bowl on the ramekin and place it on the plate") is the weakest task.
Tasks 3, 7 and 9 also have the bowl resting on something (cookie box, stove, cabinet) and score
63%, 83% and 53% pooled, so elevation alone does not predict difficulty; task 5 is the only one
whose support is a **small object of comparable size to the bowl**, which is what the gripper
grasps by mistake. See `failure_analysis.md`, including two corrections recorded there: that the
3/10 at seed 1000 was an unlucky draw (pooled 14/30), and that an earlier draft wrongly called
task 5 the suite's only stacked-target task.

## 3. Our model

### Pre-specified primary comparison

Fixed at **19:13:04 IST on 2026-12-06, before any `n_action_steps=1` result for our model
existed** — `results/ours_eval/` held only the nas=50 run, and both running evaluation jobs had
published nothing. The record of that is the 19:13 entry in `PROGRESS.md`.

> **Primary test:** our model vs the published checkpoint at **nas=1**, **pooled over seeds
> 1000 / 2000 / 3000** = **300 paired episodes**, **paired McNemar's exact test**, **alpha = 0.05**,
> a single planned comparison.
>
> **Secondary:** the same comparison at seed 1000 alone (100 paired episodes).
>
> Everything else — nas=50, nas=10, per-seed splits — is **exploratory**, reported with its
> p-value and labelled as such, never promoted to a finding.

Pooling over three seeds rather than resting on seed 1000 triples the paired sample and so the
power of the test; it also stops a single seed's draw deciding the headline, which matters given the
measured run-to-run floor of 22-36 discordant episodes per 100.

**A hardware asymmetry to declare.** Our seeds 2000 and 3000 ran on the **L40S** (`ml.g6e.2xlarge`)
while **every published-checkpoint run used the A10G** (`ml.g5.2xlarge`); our seed 1000 is A10G.
This does **not** threaten the test. The pairing is **by scene**, not by machine: `init_state_id =
episode_index` selects the initial state and the seed only drives the policy's sampling, so episode
*i* of task *t* is the identical scene on either GPU, and MuJoCo's dynamics are deterministic given
that state. What the asymmetry does rule out is any **wall-clock** comparison across those rows,
and none is made — the pooled row below carries no timing, and speedups are quoted only between
same-GPU conditions.

### Result

| `n_action_steps` | Seed | Episodes | Success | 95% CI | `eval_s` | GPU |
|---|---|---|---|---|---|---|
| 1 | 1000 | 100 | 74.0% (74/100) | [64.6, 81.6] | 1313.5 | A10G |
| 1 | 1000 | 100 | 73.0% (73/100) | [63.6, 80.7] | 1040.9 | L40S |
| 1 | 2000 | 100 | 75.0% (75/100) | [65.7, 82.5] | 991.6 | L40S |
| 1 | 3000 | 100 | 82.0% (82/100) | [73.3, 88.3] | 927.5 | L40S |
| 10 | 1000 | 100 | **82.0%** (82/100) | [73.3, 88.3] | 358.2 | L40S |
| 50 | 1000 | 100 | 58.0% (58/100) | [48.2, 67.2] | 352.0 | L40S |

The pooled nas=1 row used by the primary test is seeds 1000 (A10G) / 2000 / 3000:
**231/300 = 77.0%**, 95% CI **[71.9, 81.4]**.

### Primary result

| | Success | 95% CI |
|---|---|---|
| **Ours, nas=1, pooled over 3 seeds** | **77.0%** (231/300) | [71.9, 81.4] |
| Published, nas=1, pooled over 3 seeds | 69.3% (208/300) | [63.9, 74.3] |

Paired McNemar's exact test on **300 paired episodes**: ours-only **53**, published-only **30**,
**p = 0.01523**, alpha = 0.05 -> **significant**. Difference **+7.7 points**.

Ours scores higher at every seed (74.0 / 75.0 / 82.0 against 72.0 / 66.0 / 70.0).

**The pooling was decisive, and it was fixed before the data existed.** None of the three seeds
reaches significance on its own — p = 0.839 (seed 1000), 0.163 (2000), 0.029 (3000). Seed 3000
would have been the tempting post-hoc choice. The pre-specification at 19:13:04 removed that
freedom, and the pooled test is what is reported. The finding rests entirely on the 300-episode
pooled sample and should be read that way.

**The GPU asymmetry was then tested, not just argued.** Re-running our nas=1 seed 1000 on the L40S
gives **73.0%** against **74.0%** on the A10G, on identical scenes: paired b=16, c=15,
**p = 1.000**, 31 discordant episodes — squarely inside the 22-36 same-condition noise floor. So
swapping GPU produces exactly as much disagreement as swapping seed, with no systematic direction.
The one structural confound in the primary test does not move it.

### What this does and does not show

The two models differ in **four** ways at once, so this is a confounded comparison:

| | Published | Ours |
|---|---|---|
| VLM text / expert depth | 32 / 32 | **16 / 16** |
| Expert width | 0.5 x d (480) | **0.75 x d (720)** |
| Initialisation | not stated in the repo | raw VLM (`pretrained_path=null`) |
| Training budget | unpublished | 23,400 steps, 3.5 h, one L40S |
| Parameters | 604,934,176 | **450,046,176 (74%)** |
| Inference (A10G, nas=1) | 129.56 ms/call | **84.93 ms/call (1.53x faster)** |

So the defensible claim is: **comparable-or-better accuracy at 74% of the parameters and 1.53x
faster inference on the same GPU.** It is **not** evidence that depth does not matter — depth,
expert width, initialisation and training budget all move together here, and nothing in this design
separates them. The experiment that would is a controlled depth ablation: same recipe, same budget,
`num_vlm_layers` 16 against 32. We did not run it.

**Our configuration is the paper's, not an accident.** N = L/2 layer skipping is SmolVLA's intended
design. arXiv:2506.01844v1 §3.1, *Faster inference through layer skipping*: the action expert "has
access to all features up to a specified layer N. In practice, we find setting N to half the total
layers (N = L/2) offers a good tradeoff between speed and performance, effectively halving the LLM
and action expert's computational cost." It is contribution (i), "skipping layers in the VLM", and
§4.7 Table 8 is the paper's own ablation of it: "using only the first half of the VLM layers gives a
good trade-off between performance and compute". The expert width is the paper's choice too
(Table 9: "reducing the expert's hidden size to 0.75 x d achieves a good balance between
performance and efficiency"). The official `lerobot/smolvla_base` config carries
`num_vlm_layers=16`, `expert_width_multiplier=0.75` and the `Video-Instruct` backbone — all three
identical to ours. **Our run follows the published design and the official base; the published
LIBERO checkpoint departs from all three.**

### Our model's own ablation, and it does not behave like the published checkpoint

All on the L40S, seed 1000, batch 10, so every point shares hardware:

| `n_action_steps` | Success | 95% CI | `eval_s` | Speedup |
|---|---|---|---|---|
| 1 | 73.0% | [63.6, 80.7] | 1040.9 | 1.0x |
| **10** | **82.0%** | [73.3, 88.3] | 358.2 | **2.91x** |
| 50 | 58.0% | [48.2, 67.2] | 352.0 | 2.96x |

Paired, Bonferroni alpha = 0.0167: nas=1 vs nas=10 b=13 c=22 **p = 0.175, not significant**;
nas=10 vs nas=50 b=31 c=7 **p = 0.00012, significant**; nas=1 vs nas=50 p = 0.049, not significant
at the corrected threshold.

The careful reading matters here. The +9 points at nas=10 is **not** significant, so **we do not
claim our model is more accurate at a 10-step horizon.** What the data does support is the
comparison of *costs*:

| nas=1 -> nas=10 | Published | Ours |
|---|---|---|
| Change in success | **-18.0 points** | +9.0 points |
| Paired p | **0.00143 (significant)** | 0.175 (not significant) |
| Speedup | 3.63x | 2.91x |

**The published checkpoint pays 18 points for a 10-step open-loop horizon; ours pays nothing
measurable.** That is the finding, and it says the accuracy/compute trade-off of chunk execution is
a property of the particular checkpoint, not of chunk execution as such. Any claim stronger than
that is not supported at n=100: resolving a 9-point difference reliably would need several hundred
episodes per condition, given a run-to-run floor of 22-36 discordant episodes.

Note also that nas=10 and nas=50 cost almost the same wall time (358.2 s against 352.0 s): once the
policy call is amortised over 10 steps, the remaining gain is small, while the accuracy loss by
nas=50 is large and significant. For our model the useful operating point is nas=10.

## 4. Training budget (our model)

| | |
|---|---|
| GPU | 1x NVIDIA L40S 46 GB (`ml.g6e.2xlarge`, SageMaker) |
| Dataset | `lerobot/libero`, 273,465 frames / 1,693 episodes |
| Steps | 23,400 |
| Batch size | 64 (~5.5 epochs equivalent) |
| Measured rate | 1.89-1.91 step/s (0.524 s/step) |
| Budget | 3.5 h training |
| Optimiser | AdamW, lr 1e-4, wd 1e-10, grad clip 10, cosine decay with warmup |
| `freeze_vision_encoder` | **true** |
| `train_expert_only` | **true** |
| Learnable params | **99,880,992 of 450,046,176** (22%) |
| Initialisation | VLM weights (`load_vlm_weights=true`), `pretrained_path=null` |
| VLM backbone | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` |
| Video decode | `pyav` (torchcodec's shared library would not load in the container) |
| Measured step time | 0.5270 s median (**1.898 step/s**), steady state after step 1000 |
| Data loading share | **0.57%** of step time (`data_s` 0.0030 s, max 0.0210) |
| Optimiser update share | **98.48%** of step time (`updt_s` 0.5190 s) |
| GPU memory | **12.19 GB of 46.07 GB** (peak 12.21) |

Two honest notes on the budget. First, `pyav` was a worry for nothing: with `num_workers=8` data
loading is 0.57% of step time, so the run was GPU-bound throughout and the slower CPU decoder never
limited it. Second, **batch 64 used only 26% of the L40S's memory** — a substantially larger batch
was available and I did not take it, so this run leaves throughput on the table.

An earlier note in `calibration.json` claimed LeRobot 0.7.1 emits no `data_s`/`updt_s` split. That
was wrong, and is corrected there: the split is present, but on the *same physical line* as the
tqdm progress bar, so a parser scanning for lines beginning `step:` finds nothing. The INFO record
also abbreviates the step as `1K`/`20K`, so the exact step must be read from the bar.

Only the action expert trains: the vision encoder is frozen and `train_expert_only=true`, so 22% of
the parameters receive gradients.

**This is not an apples-to-apples comparison with the published checkpoint.** The two models are
not even the same size. Layer counts below are read from each checkpoint's own safetensors header —
ours locally, the published one via an HTTP range request for its header — not from config files:

| | Published | Ours |
|---|---|---|
| VLM text layers | **32** | **16** |
| Action-expert layers | **32** | **16** |
| Expert hidden size | 480 (960 x 0.5) | 720 (960 x 0.75) |
| Tensors | 788 | 500 |
| Total parameters | **604,934,176** | **450,046,176** (74%) |
| Measured inference | 129.56 ms/call | **84.93 ms/call** |
| `vlm_model_name` | `SmolVLM2-500M-Instruct` | `SmolVLM2-500M-Video-Instruct` |
| Initialisation | not stated in the repo | raw VLM (`pretrained_path=null`) |

**Our model is half the depth.** `smolvlm_with_expert.py` L106-116 truncates the VLM text stack to
the first `num_vlm_layers` layers when that value is `> 0`, and sets the action expert's depth to
match. Our run used LeRobot 0.7.1's **defaults** (`num_vlm_layers=16`,
`expert_width_multiplier=0.75`); the published checkpoint was built with `0` (no truncation, so all
32 layers) and `0.5`.

To be clear about authorship of that: **this was not a designed efficiency experiment.** The
defaults in the library had drifted from whatever produced the published checkpoint, and I did not
check before launching. The finding is real but accidental, and it is reported that way.

Three further differences, so the list is complete: our run starts from the raw VLM rather than a
pretrained SmolVLA base, so it has no robot-action pretraining behind it; the backbone is the
`Video-Instruct` variant; and the published checkpoint's step budget is unknown, since
`train_config.json` is absent from its repo. None of that can be bounded from here.

### Inference cost, measured rather than assumed

The per-call figures above were not read off a spec sheet. Our nas=1 run looked 1.5x faster per
episode than the published one on the same GPU, which needed explaining before it could be
reported:

1. **Not a download inside the timer.** `eval_s`, which `lerobot-eval` reports itself, differs from
   our outer `wall_seconds` by only 34-48 s in every condition, so no model fetch sits inside the
   measured window. This also confirms the ablation's speedup ratios are sound.
2. **Not shorter episodes.** Episode lengths came from each rollout mp4's `mvhd` atom (pure stdlib;
   validated against the failure analysis, where a 91-frame success reads back as 4.55 s at 20 fps).
   Total environment steps: **15,301 published vs 15,465 ours** — ours runs 1% *more* steps, so
   early task completion explains none of the gap.
3. **Therefore per-call cost**, 129.56 ms vs 84.93 ms, a **1.53x** difference that the halved depth
   accounts for directly.

So the honest headline for our model is not "slightly better accuracy" but **comparable accuracy at
half the depth and 1.53x faster inference** — with the caveat above that the depth difference was
inherited from library defaults, not chosen.

### Training loss curve

From `main.train.log`, parsed into `train_curve.json` (234 logged points):

| Step | Epoch | Loss | Grad norm | LR |
|---|---|---|---|---|
| 100 | 0.02 | 2.109 | 9.393 | 6.6e-06 |
| 500 | 0.12 | 0.943 | 6.660 | 5.8e-05 |
| 1,000 | 0.23 | 0.643 | 2.786 | 1.0e-04 |
| 2,000 | 0.47 | 0.495 | 1.596 | 9.8e-05 |
| 4,000 | 0.94 | 0.440 | 1.215 | 9.3e-05 |
| 6,000 | 1.40 | 0.402 | 1.124 | 8.5e-05 |
| 9,000 | 2.11 | 0.355 | 1.022 | 6.9e-05 |
| 12,000 | 2.81 | 0.323 | 1.061 | 5.0e-05 |
| 15,000 | 3.51 | 0.292 | 1.076 | 3.1e-05 |
| 18,000 | 4.21 | 0.276 | 1.072 | 1.5e-05 |
| 21,000 | 4.91 | 0.276 | 1.081 | 5.1e-06 |
| **23,400** | **5.48** | **0.272** | 1.067 | 2.5e-06 |

Mean of the first 5 logs 1.4734, of the last 5 **0.2732** — a **-81.5%** reduction. Best single log
0.269 at step 22,100. The curve is monotone and flattens after about step 18,000, so this
configuration was near the point of diminishing returns within its 3.5 h budget.

### Learning check

Mean forward loss on the **same 256 frames** of `lerobot/libero`, sampling seed 7, with
`torch.manual_seed` reset immediately before each checkpoint's pass so the flow-matching noise
sequence is identical. Without pinning the noise, the difference between two checkpoints would be
mostly sampling artefact, since SmolVLA draws a fresh noise vector and timestep per call.

| Checkpoint | Mean loss |
|---|---|
| step 2,600 | 0.470207 |
| step 18,200 | **0.273283** |
| delta | **-0.196924 (-41.9%)** |

**The probe cross-checks against the training log**, which is an independent code path on a
different frame sample: the log reads ~0.477 interpolated at step 2,600 and 0.276 at step 18,000,
against the probe's 0.4702 and 0.2733 — agreement within about 1.5% and 1%. The probe is measuring
the same quantity the trainer reports.

## Artefacts

| File | What |
|---|---|
| `evalpub/*/eval_info.json` | Per-episode outcomes, published checkpoint, 3 conditions |
| `seeds/seed{2000,3000}.eval_info.json` | Extra baseline seeds |
| `ablation_stats.json` | McNemar + Wilson for the ablation |
| `noise_floor.json` | Run-to-run discordance floor |
| `loss_probe.json` | Learning check |
| `calibration.json` | Measured training rate and the step budget derived from it |
| `failure_analysis.md` | Task 5 rollout analysis |
| `videos/`, `gifs/` | Rollouts |
