#!/usr/bin/env python3
"""Turn our model's evaluation outputs into the markdown that goes into RESULTS.md and README.md.

    .venv-aws/bin/python aws/finalize.py

Discovers every condition under results/ours_eval/<name>/eval_info.json, pairs each against the
published baseline on the same scenes, and prints ready-to-paste markdown plus a JSON record. It
exists so the final write-up is a mechanical step rather than hand-copied numbers at the end of a
long day.

GPU is tracked per condition because wall-clock times are only comparable within one GPU type.
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze import load_outcomes, mcnemar_exact, two_proportion_z, wilson  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OURS_DIR = ROOT / "results" / "ours_eval"

BASELINE = {
    1: ROOT / "results/evalpub/baseline_default/eval_info.json",   # published default == nas 1
    10: ROOT / "results/evalpub/ablation_nas10/eval_info.json",
    50: ROOT / "results/evalpub/ablation_nas50/eval_info.json",
}
BASE_SEEDS = {2000: ROOT / "results/seeds/seed2000.eval_info.json",
              3000: ROOT / "results/seeds/seed3000.eval_info.json"}

# Which instance each of our conditions ran on. Wall times never cross this boundary.
GPU = {"ml.g5.2xlarge": "A10G", "ml.g6e.2xlarge": "L40S"}


def parse_name(name):
    """ours_nas1_seed1000 -> (1, 1000). eval_ours -> (50, 1000), the train job's own default eval."""
    if name == "eval_ours":
        return 50, 1000
    m = re.match(r".*?nas(\d+)_seed(\d+)$", name)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def load_conditions():
    out = {}
    if not OURS_DIR.exists():
        sys.exit(f"no {OURS_DIR}; download our model's conditions first")
    for info in sorted(OURS_DIR.glob("*/eval_info.json")):
        name = info.parent.name
        nas, seed = parse_name(name)
        if nas is None:
            print(f"  ! skipping unrecognised condition {name}", file=sys.stderr)
            continue
        wt = next(info.parent.glob("*.walltime.json"), None)
        meta = json.loads(wt.read_text()) if wt else {}
        gpu_file = info.parent / "gpu.txt"
        out[name] = {
            "nas": nas, "seed": seed, "outcomes": load_outcomes(info),
            "wall_s": meta.get("wall_seconds"),
            "gpu": gpu_file.read_text().strip() if gpu_file.exists() else "?",
            "info": info,
        }
    return out


def row(outcomes):
    s, n = sum(outcomes.values()), len(outcomes)
    lo, hi = wilson(s, n)
    return s, n, 100 * s / n, lo, hi


def paired(a, b):
    keys = sorted(set(a) & set(b))
    bb = sum(1 for k in keys if a[k] and not b[k])
    cc = sum(1 for k in keys if not a[k] and b[k])
    return bb, cc, len(keys), mcnemar_exact(bb, cc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.0167)
    a = ap.parse_args()

    cond = load_conditions()
    if not cond:
        sys.exit("no conditions found")
    report = {"alpha": a.alpha, "conditions": {}, "comparisons": []}

    # ---------------------------------------------------------------- our model's own table
    print("### Our model: `smolvla_libero_main` (23,400 steps, 3.5 h on one L40S)\n")
    print("| `n_action_steps` | Seed | Episodes | Success | 95% CI | Eval wall time | GPU |")
    print("|---|---|---|---|---|---|---|")
    for name in sorted(cond, key=lambda n: (cond[n]["nas"], cond[n]["seed"])):
        c = cond[name]
        s, n, pc, lo, hi = row(c["outcomes"])
        wall = f"{c['wall_s']:.0f} s" if c["wall_s"] else "-"
        print(f"| {c['nas']} | {c['seed']} | {n} | {pc:.1f}% ({s}/{n}) | "
              f"[{lo:.1f}, {hi:.1f}] | {wall} | {c['gpu']} |")
        report["conditions"][name] = {"nas": c["nas"], "seed": c["seed"], "successes": s, "n": n,
                                      "pc_success": round(pc, 1), "ci95": [round(lo, 1), round(hi, 1)],
                                      "wall_s": c["wall_s"], "gpu": c["gpu"]}

    # pooled over seeds at nas=1
    nas1 = [c for c in cond.values() if c["nas"] == 1]
    if len(nas1) > 1:
        s = sum(sum(c["outcomes"].values()) for c in nas1)
        n = sum(len(c["outcomes"]) for c in nas1)
        lo, hi = wilson(s, n)
        print(f"| **1** | **pooled** | **{n}** | **{100*s/n:.1f}% ({s}/{n})** | "
              f"**[{lo:.1f}, {hi:.1f}]** | - | mixed |")
        report["pooled_nas1"] = {"successes": s, "n": n, "pc_success": round(100*s/n, 1),
                                 "ci95": [round(lo, 1), round(hi, 1)]}

    # ---------------------------------------- PRE-SPECIFIED PRIMARY TEST (fixed 19:13, pre-data)
    # Ours vs published at nas=1, pooled over seeds 1000/2000/3000: 300 paired episodes,
    # McNemar exact, alpha 0.05, one planned comparison. The paired unit is
    # (seed, task, episode): the same scene AND the same policy-sampling seed on both sides.
    print("\n### PRIMARY (pre-specified): ours vs published, nas=1, pooled over 3 seeds\n")
    ours_pool, pub_pool, missing = {}, {}, []
    for seed, pub_path in [(1000, BASELINE[1]), (2000, BASE_SEEDS[2000]), (3000, BASE_SEEDS[3000])]:
        mine = next((c for c in cond.values() if c["nas"] == 1 and c["seed"] == seed), None)
        if mine is None or not Path(pub_path).exists():
            missing.append(seed)
            continue
        for k, v in mine["outcomes"].items():
            ours_pool[(seed, *k)] = v
        for k, v in load_outcomes(pub_path).items():
            pub_pool[(seed, *k)] = v
    if missing and not ours_pool:
        print("> **Not yet available:** none of the three nas=1 seed runs have landed, so the "
              "pre-specified primary test cannot be computed.\n")
    elif missing:
        print(f"> **Incomplete:** seed(s) {missing} missing, so this is NOT the pre-specified "
              f"300-episode test. Computed on {len(ours_pool)} paired episodes instead, and "
              f"reported as incomplete rather than presented as the primary result.\n")
    if ours_pool:
        bb, cc, n, pr = paired(ours_pool, pub_pool)
        so, sb = sum(ours_pool.values()), sum(pub_pool.values())
        lo_o, hi_o = wilson(so, n)
        lo_b, hi_b = wilson(sb, n)
        sig = "**SIGNIFICANT**" if pr < 0.05 else "not significant"
        print(f"| | Success | 95% CI |")
        print(f"|---|---|---|")
        print(f"| Ours, nas=1, pooled | **{100*so/n:.1f}%** ({so}/{n}) | [{lo_o:.1f}, {hi_o:.1f}] |")
        print(f"| Published, nas=1, pooled | {100*sb/n:.1f}% ({sb}/{n}) | [{lo_b:.1f}, {hi_b:.1f}] |")
        print(f"\nPaired McNemar exact on {n} paired episodes: ours-only **{bb}**, "
              f"published-only **{cc}**, **p = {pr:.5f}**, alpha = 0.05 -> {sig}.")
        print(f"Difference: **{100*so/n - 100*sb/n:+.1f} points**.")
        report["primary_test"] = {
            "specification": "ours vs published, nas=1, pooled seeds 1000/2000/3000, "
                             "McNemar exact, alpha=0.05, single planned comparison",
            "fixed_at": "2026-12-06T19:13:04+05:30, before any nas=1 result existed",
            "complete": not missing, "missing_seeds": missing,
            "n_paired": n, "ours_successes": so, "published_successes": sb,
            "ours_pc": round(100*so/n, 1), "published_pc": round(100*sb/n, 1),
            "ours_ci95": [round(lo_o, 1), round(hi_o, 1)],
            "published_ci95": [round(lo_b, 1), round(hi_b, 1)],
            "delta_points": round(100*so/n - 100*sb/n, 1),
            "ours_only": bb, "published_only": cc,
            "mcnemar_p_exact": round(pr, 6), "alpha": 0.05,
            "significant": bool(pr < 0.05),
        }

    # ------------------------------------------------- paired: ours vs published, same scenes
    print(f"\n### Secondary and exploratory comparisons (alpha = {a.alpha} where corrected)\n")
    print("| Comparison | n | ours only | published only | p (exact) | Verdict |")
    print("|---|---|---|---|---|---|")
    for name, c in sorted(cond.items(), key=lambda kv: (kv[1]["nas"], kv[1]["seed"])):
        base_path = BASELINE.get(c["nas"]) if c["seed"] == 1000 else BASE_SEEDS.get(c["seed"])
        if c["seed"] != 1000 and c["nas"] != 1:
            base_path = None
        if not base_path or not Path(base_path).exists():
            continue
        base = load_outcomes(base_path)
        bb, cc, n, p = paired(c["outcomes"], base)
        verdict = "**significant**" if p < a.alpha else "not significant"
        kind = "secondary" if (c["nas"] == 1 and c["seed"] == 1000) else "exploratory"
        label = f"ours vs published, nas={c['nas']}, seed {c['seed']} ({kind})"
        print(f"| {label} | {n} | {bb} | {cc} | {p:.5f} | {verdict} |")
        z, pz = two_proportion_z(sum(c['outcomes'].values()), n, sum(base.values()), n)
        report["comparisons"].append({"comparison": label, "n": n, "ours_only": bb,
                                      "published_only": cc, "mcnemar_p_exact": round(p, 6),
                                      "unpaired_z": round(z, 3), "unpaired_p": round(pz, 6),
                                      "significant": bool(p < a.alpha)})

    # -------------------------------------------------------------------- per-task comparison
    primary = next((c for c in cond.values() if c["nas"] == 1 and c["seed"] == 1000), None)
    if primary and BASELINE[1].exists():
        base = load_outcomes(BASELINE[1])
        print("\n### Per-task, nas=1, seed 1000\n")
        print("| Task | Ours | Published | Delta |")
        print("|---|---|---|---|")
        tasks = sorted({k[1] for k in primary["outcomes"]})
        per_task = {}
        for t in tasks:
            o = sum(v for k, v in primary["outcomes"].items() if k[1] == t)
            b = sum(v for k, v in base.items() if k[1] == t)
            tot = sum(1 for k in primary["outcomes"] if k[1] == t)
            mark = "" if o == b else (" **+**" if o > b else " **-**")
            print(f"| t{t} | {o}/{tot} | {b}/{tot} | {o-b:+d}{mark} |")
            per_task[f"t{t}"] = {"ours": o, "published": b, "n": tot}
        so, sb = sum(primary["outcomes"].values()), sum(base.values())
        print(f"| **total** | **{so}/{len(primary['outcomes'])}** | "
              f"**{sb}/{len(base)}** | **{so-sb:+d}** |")
        report["per_task_nas1_seed1000"] = per_task

    out = ROOT / "results" / "ours_stats.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
