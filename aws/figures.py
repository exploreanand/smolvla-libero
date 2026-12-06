#!/usr/bin/env python3
"""Generate the README's figures as dependency-free SVG.

    .venv-aws/bin/python aws/figures.py

Hand-written SVG rather than matplotlib: nothing to install, the output is small, text-diffable and
renders inline on GitHub, and it regenerates deterministically from the JSON in results/.
Re-run it after new conditions land; it uses whatever is present.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

INK, GRID, ACCENT, OURS = "#1f2328", "#d8dee4", "#0969da", "#bc4c00"

HEAD = ('<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        'viewBox="0 0 {w} {h}" font-family="ui-sans-serif,-apple-system,Segoe UI,Helvetica,sans-serif">'
        '<rect width="{w}" height="{h}" fill="#ffffff"/>')


def txt(x, y, s, size=12, fill=INK, anchor="start", weight="400"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>')


def loss_curve():
    d = json.loads((ROOT / "results/train_curve.json").read_text())
    pts = [(r["step"], r["loss"]) for r in d["curve"]]
    W, H = 720, 380
    L, R, T, B = 70, 24, 46, 52
    pw, ph = W - L - R, H - T - B
    xmax = max(p[0] for p in pts)
    ymax = 2.2

    def px(s): return L + pw * s / xmax
    def py(v): return T + ph * (1 - v / ymax)

    out = [HEAD.format(w=W, h=H)]
    out.append(txt(L, 24, "Training loss, our SmolVLA on lerobot/libero", 15, INK, weight="600"))
    out.append(txt(L, 39, "23,400 steps, batch 64, one L40S, 3.5 h", 11, "#656d76"))
    for i in range(6):
        v = ymax * i / 5
        y = py(v)
        out.append(f'<line x1="{L}" y1="{y:.1f}" x2="{L+pw}" y2="{y:.1f}" stroke="{GRID}"/>')
        out.append(txt(L - 10, y + 4, f"{v:.1f}", 11, "#656d76", "end"))
    for s in (0, 5000, 10000, 15000, 20000, xmax):
        x = px(s)
        out.append(f'<line x1="{x:.1f}" y1="{T+ph}" x2="{x:.1f}" y2="{T+ph+5}" stroke="#656d76"/>')
        out.append(txt(x, T + ph + 20, f"{s//1000}k" if s else "0", 11, "#656d76", "middle"))
    out.append(txt(L + pw / 2, H - 12, "training step", 12, "#656d76", "middle"))
    out.append(txt(16, T + ph / 2, "loss", 12, "#656d76", "middle")
               .replace("<text", f'<text transform="rotate(-90 16 {T+ph/2:.1f})"'))
    path = " ".join(f"{'M' if i == 0 else 'L'}{px(s):.1f},{py(v):.1f}" for i, (s, v) in enumerate(pts))
    out.append(f'<path d="{path}" fill="none" stroke="{ACCENT}" stroke-width="2"/>')
    for s, v, dy, anchor in ((pts[0][0], pts[0][1], -10, "start"),
                             (pts[-1][0], pts[-1][1], -12, "end")):
        out.append(f'<circle cx="{px(s):.1f}" cy="{py(v):.1f}" r="3.5" fill="{ACCENT}"/>')
        out.append(txt(px(s) + (6 if anchor == "start" else -6), py(v) + dy,
                       f"{v:.3f} @ step {s:,}", 11, ACCENT, anchor, "600"))
    out.append("</svg>")
    (FIG / "loss_curve.svg").write_text("\n".join(out))
    return "loss_curve.svg"


def tradeoff():
    """Success against eval-time speedup. Only same-GPU points share a series."""
    pub = json.loads((ROOT / "results/ablation_stats.json").read_text())["conditions"]
    base_wall = 1982.4   # eval_s, lerobot-eval's own timer
    series = [("Published checkpoint (A10G)", ACCENT, [
        (1, pub["nas=1"]["pc_success"], base_wall / 1982.4),
        (10, pub["nas=10"]["pc_success"], base_wall / 545.5),
        (50, pub["nas=50"]["pc_success"], base_wall / 420.8),
    ])]

    # Our model: the complete L40S / seed 1000 / batch 10 series, so every point shares hardware.
    import glob, sys
    sys.path.insert(0, str(Path(__file__).parent))
    from finalize import parse_name
    ours = {}
    for d in glob.glob(str(ROOT / "results/ours_l40s/*/eval_info.json")) + \
             [str(ROOT / "results/ours_eval/eval_ours/eval_info.json")]:
        d = Path(d)
        if not d.exists():
            continue
        name = d.parent.name
        nas, seed = parse_name(name)
        if nas is None or seed != 1000:
            continue
        o = json.loads(d.read_text())["overall"]
        ours[nas] = (o["pc_success"], o["eval_s"])
    if 1 in ours and len(ours) > 1:
        ref = ours[1][1]
        series.append(("Our model (L40S)", OURS,
                       [(n, ours[n][0], ref / ours[n][1]) for n in sorted(ours)]))

    W, H = 720, 400
    L, R, T, B = 66, 150, 46, 52
    pw, ph = W - L - R, H - T - B
    xmax = max(p[2] for s in series for p in s[2]) * 1.12

    def px(v): return L + pw * (v - 1) / (xmax - 1)
    def py(v): return T + ph * (1 - v / 100)

    out = [HEAD.format(w=W, h=H)]
    out.append(txt(L, 24, "Accuracy vs inference compute: open-loop chunk execution", 15, INK, weight="600"))
    out.append(txt(L, 39, "label = n_action_steps; chunk_size = 50 throughout", 11, "#656d76"))
    for i in range(6):
        v = 20 * i
        y = py(v)
        out.append(f'<line x1="{L}" y1="{y:.1f}" x2="{L+pw}" y2="{y:.1f}" stroke="{GRID}"/>')
        out.append(txt(L - 10, y + 4, f"{v}%", 11, "#656d76", "end"))
    for v in (1, 2, 3, 4, 5):
        if v > xmax:
            break
        x = px(v)
        out.append(f'<line x1="{x:.1f}" y1="{T+ph}" x2="{x:.1f}" y2="{T+ph+5}" stroke="#656d76"/>')
        out.append(txt(x, T + ph + 20, f"{v}x", 11, "#656d76", "middle"))
    out.append(txt(L + pw / 2, H - 12, "eval-time speedup (same GPU)", 12, "#656d76", "middle"))
    out.append(txt(14, T + ph / 2, "success rate", 12, "#656d76", "middle")
               .replace("<text", f'<text transform="rotate(-90 14 {T+ph/2:.1f})"'))
    for li, (name, colour, pts) in enumerate(series):
        pts = sorted(pts, key=lambda p: p[2])
        d = " ".join(f"{'M' if i == 0 else 'L'}{px(s):.1f},{py(v):.1f}"
                     for i, (_, v, s) in enumerate(pts))
        out.append(f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="2"/>')
        for nas, v, s in pts:
            out.append(f'<circle cx="{px(s):.1f}" cy="{py(v):.1f}" r="4.5" fill="{colour}"/>')
            out.append(txt(px(s), py(v) - 11, f"{nas}", 11, colour, "middle", "700"))
            out.append(txt(px(s), py(v) + 20, f"{v:.0f}%", 10, "#656d76", "middle"))
        out.append(f'<circle cx="{L+pw+22}" cy="{T+6+li*20}" r="4.5" fill="{colour}"/>')
        out.append(txt(L + pw + 32, T + 10 + li * 20, name, 11, INK))
    out.append("</svg>")
    (FIG / "tradeoff.svg").write_text("\n".join(out))
    return "tradeoff.svg"


if __name__ == "__main__":
    for f in (loss_curve(), tradeoff()):
        print(f"wrote results/figures/{f}  ({(FIG / f).stat().st_size // 1024} KiB)")
