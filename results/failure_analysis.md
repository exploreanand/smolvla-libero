# Failure analysis: LIBERO-Spatial task 5 (published checkpoint, baseline run)

Task 5 — *"pick up the black bowl on the ramekin and place it on the plate"* — is the weakest task
for `HuggingFaceVLA/smolvla_libero`: **3/10** versus 72/100 across the suite, and 10/10 on task 7.

**Correction (18:48):** an earlier version of this file said task 5 was the only task whose target
object is stacked on another. That is wrong — reading the task descriptions, tasks 3, 5, 7 and 9 all
have the bowl resting on something (a cookie box, a ramekin, a stove, a wooden cabinet), and task 4
has it inside a drawer. What is actually distinctive about task 5 is that its support is a **small
object of comparable size to the bowl** (a ramekin), not a large flat surface. That matches the
failure mode below, where the gripper closes on the bowl-plus-ramekin stack and lifts or topples the
ramekin.

Elevation alone does not predict difficulty: pooled over the three seeds the supported-target tasks
score t7 (stove) 83%, t3 (cookie box) 63%, t9 (cabinet) 53%, t5 (ramekin) 47%. Only task 5's support
is small enough to be grasped by mistake.

## Evidence (3 failure rollouts + 1 success, 8 frames sampled per episode)

| Episode | Frames | Outcome |
|---|---|---|
| ep5 (success) | 91 | Clean grasp of the bowl on the first approach, transported, released on the plate; episode ends early. |
| ep0 (failure) | 280 | Grasps the stack and ends up **holding the ramekin** in the air. The bowl is displaced to the plate area but not registered as placed. Never released. |
| ep2 (failure) | 280 | Disturbs the stack, at one point **lifts the plate itself**, and finishes holding an object aloft. No placement. |
| ep4 (failure) | 280 | **Knocks the bowl off the ramekin**; bowl and ramekin end up separate on the table, plate empty. |

## What goes wrong

1. **Grasp, not grounding.** In all three failures the arm travels to the correct object and the
   correct destination region, so the language instruction is understood. The error is the grasp
   height and aperture: aimed at the *stack* rather than the bowl rim, it catches the ramekin
   underneath, destabilises the stack, or closes on a neighbouring object (the plate in ep2).
2. **Placement is never reached.** Because the wrong object (or no object) is held, the release
   either does not happen or happens with the wrong item, so the success predicate never fires.
3. **No recovery.** Every failure runs the full 280-step limit while the success ends at 91. After a
   failed grasp the policy keeps executing its chunk without re-approaching. Wrong-object grasps
   are retained to the end of the episode rather than dropped and retried.

## Implication

The weakness is fine-grained grasp precision in a stacked configuration plus the absence of any
retry behaviour — not perception of the instruction or of the goal location. A success criterion
that required only proximity would score this policy considerably higher.

---

## Correction after the extra seeds (added 18:40)

The 3/10 above is a **single-seed low**, and the headline figure overstated the weakness. Across
the three baseline seeds task 5 scores **3/10 (seed 1000), 5/10 (seed 2000), 6/10 (seed 3000)** =
**14/30 (47%)**. Pooled over 30 episodes per task, the two weakest tasks are:

| Task | Pooled (3 seeds) | |
|---|---|---|
| **t5** "pick up the black bowl on the ramekin and place it on the plate" | **14/30 = 47%** | weakest |
| **t9** | 16/30 = 53% | second weakest |
| suite | 208/300 = 69.3% | |

So task 5 is genuinely the weakest task in the suite, and the mechanism described above (grasping
the stack rather than the bowl rim) is what the rollouts show. But the gap to the suite average is
about **22 points, not the 39 points** that 3/10 vs 72% implied. The qualitative reading stands;
the magnitude does not. Nothing in the analysis above was re-selected after seeing the extra seeds
— the three failure rollouts were chosen from seed 1000 before seeds 2000/3000 existed.
