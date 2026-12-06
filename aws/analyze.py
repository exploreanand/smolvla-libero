#!/usr/bin/env python3
"""Paired significance testing for LIBERO evaluation conditions.

    .venv-aws/bin/python aws/analyze.py name=path/to/eval_info.json [name=...] [--alpha 0.0167]

Every condition in this project is evaluated with the same seed and `--env.init_states=true`, so
episode i of task t is the *same* initial scene in every condition. The outcomes are therefore
paired, and a paired test is both more appropriate and far more powerful than comparing two
independent Wilson intervals: it conditions on scene difficulty instead of treating each run as a
fresh sample.

Primary test: McNemar on the discordant pairs. With b = (A succeeded, B failed) and
c = (A failed, B succeeded), only b and c carry information; episodes both conditions get right or
both get wrong tell us nothing about which is better. We use the exact two-sided binomial form,
which is correct for the small discordant counts typical at n=100, and also report the
continuity-corrected chi-square for reference.

Wilson intervals are still reported per condition, because they describe each condition's own
uncertainty, which the paired test does not.
"""

import argparse
import json
import math
import sys
from pathlib import Path


def wilson(successes, n, z=1.96):
    """95% Wilson score interval, matching what lerobot-eval reports."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return 100 * (centre - half), 100 * (centre + half)


def load_outcomes(path):
    """{(task_id, episode_index): bool}, keyed so conditions line up episode by episode."""
    info = json.loads(Path(path).read_text())
    out = {}
    for task in info["per_task"]:
        for i, ok in enumerate(task["metrics"]["successes"]):
            out[(task["task_group"], task["task_id"], i)] = bool(ok)
    return out


def mcnemar_exact(b, c):
    """Two-sided exact binomial p-value on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2 * tail)


def mcnemar_chi2(b, c):
    """Continuity-corrected chi-square statistic and its p-value (1 df)."""
    n = b + c
    if n == 0:
        return 0.0, 1.0
    chi2 = (abs(b - c) - 1) ** 2 / n
    p = math.erfc(math.sqrt(chi2 / 2))  # survival function of chi2(1)
    return chi2, p


def two_proportion_z(s1, n1, s2, n2):
    """Unpaired two-proportion z-test - reported only as a footnote."""
    p1, p2 = s1 / n1, s2 / n2
    pooled = (s1 + s2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (p1 - p2) / se
    return z, math.erfc(abs(z) / math.sqrt(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("conditions", nargs="+", help="name=path/to/eval_info.json")
    ap.add_argument("--alpha", type=float, default=0.0167,
                    help="significance threshold (default: Bonferroni for 3 comparisons)")
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()

    data = {}
    for spec in a.conditions:
        name, _, path = spec.rpartition("=")  # last "=", so names may contain one
        if not path:
            sys.exit(f"expected name=path, got {spec!r}")
        data[name] = load_outcomes(path)

    report = {"alpha": a.alpha, "conditions": {}, "comparisons": []}

    print(f"{'condition':<24} {'success':<12} {'95% Wilson CI'}")
    for name, out in data.items():
        s, n = sum(out.values()), len(out)
        lo, hi = wilson(s, n)
        print(f"{name:<24} {s}/{n} = {100*s/n:5.1f}%  [{lo:.1f}, {hi:.1f}]")
        report["conditions"][name] = {"successes": s, "n": n, "pc_success": round(100 * s / n, 1),
                                      "ci95": [round(lo, 1), round(hi, 1)]}

    names = list(data)
    print(f"\nPaired McNemar (exact), Bonferroni alpha = {a.alpha}")
    print(f"{'comparison':<30} {'b':>4} {'c':>4} {'p_exact':>9} {'p_chi2':>9} {'verdict'}")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            n1, n2 = names[i], names[j]
            keys = sorted(set(data[n1]) & set(data[n2]))
            if len(keys) != len(data[n1]) or len(keys) != len(data[n2]):
                print(f"  ! {n1} vs {n2}: only {len(keys)} shared episodes "
                      f"({len(data[n1])} vs {len(data[n2])}) - comparing the overlap")
            b = sum(1 for k in keys if data[n1][k] and not data[n2][k])
            c = sum(1 for k in keys if not data[n1][k] and data[n2][k])
            p_exact = mcnemar_exact(b, c)
            _, p_chi2 = mcnemar_chi2(b, c)
            s1 = sum(data[n1][k] for k in keys)
            s2 = sum(data[n2][k] for k in keys)
            z, p_z = two_proportion_z(s1, len(keys), s2, len(keys))
            verdict = "SIGNIFICANT" if p_exact < a.alpha else "not significant"
            print(f"{n1 + ' vs ' + n2:<30} {b:>4} {c:>4} {p_exact:>9.5f} {p_chi2:>9.5f} {verdict}")
            report["comparisons"].append({
                "a": n1, "b": n2, "n_paired": len(keys),
                "a_only_success": b, "b_only_success": c,
                "both_success": sum(1 for k in keys if data[n1][k] and data[n2][k]),
                "both_fail": sum(1 for k in keys if not data[n1][k] and not data[n2][k]),
                "mcnemar_p_exact": round(p_exact, 6),
                "mcnemar_p_chi2": round(p_chi2, 6),
                "unpaired_z": round(z, 3), "unpaired_p": round(p_z, 6),
                "significant": bool(p_exact < a.alpha),
            })

    if a.json_out:
        Path(a.json_out).write_text(json.dumps(report, indent=2))
        print(f"\nwrote {a.json_out}")


if __name__ == "__main__":
    main()
