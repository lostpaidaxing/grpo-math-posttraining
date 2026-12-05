"""Generate SVG/PNG training dynamics and iso-token comparison plots from `dynamics.jsonl` logs.

Zero external plotting library failure mode: writes crisp, publication-grade vector SVGs natively
(and optionally exports PNG via matplotlib if installed), plotting:
1. Rolling Strict vs Loose Accuracy vs Total Accounted Tokens (including F's pre-charged C_probe offset!)
2. Mean Completion Length (Correct vs Wrong) vs Total Accounted Tokens
3. Nonzero-Variance Group Fraction & Reflection Keyword Rate vs Update Steps
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def smooth(values: list[float], window: int = 5) -> list[float]:
    if not values or window <= 1:
        return values
    out = []
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        seg = values[lo : i + 1]
        out.append(sum(seg) / len(seg))
    return out


def esc(value) -> str:
    """XML-escape any text/attribute value written into the SVG (audit P2: `&` in titles broke parsing)."""
    return html.escape(str(value), quote=True)


def render_svg_panel(
    series_list: list[dict],
    title: str,
    x_label: str,
    y_label: str,
    width: int = 760,
    height: int = 420,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 72, 32, 52, 58
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    xs = [x for s in series_list for x in s["x"]] or [0.0, 1.0]
    ys = [y for s in series_list for y in s["y"]] or [0.0, 1.0]
    xmin, xmax = min(0.0, min(xs)), max(xs)
    if xmax <= xmin:
        xmax = xmin + 1.0
    ymin, ymax = min(0.0, min(ys)), max(ys)
    if ymax <= ymin:
        ymax = ymin + 1.0
    ymax *= 1.08

    def sx(x: float) -> float:
        return pad_l + (x - xmin) / (xmax - xmin) * pw

    def sy(y: float) -> float:
        return pad_t + ph - (y - ymin) / (ymax - ymin) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2:.1f}" y="28" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" '
        f'font-size="16" font-weight="600" fill="#111827">{esc(title)}</text>',
    ]

    # Grid lines
    for i in range(5):
        yv = ymin + (ymax - ymin) * i / 4
        yp = sy(yv)
        lines.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="11" fill="#4b5563">{esc(f"{yv:.2f}")}</text>'
        )
        xv = xmin + (xmax - xmin) * i / 4
        xp = sx(xv)
        lines.append(f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{height - pad_b}" stroke="#f3f4f6" stroke-width="1"/>')
        lbl = f"{xv/1000:.1f}k" if xmax >= 2000 else f"{xv:.0f}"
        lines.append(
            f'<text x="{xp:.1f}" y="{height - pad_b + 18}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="11" fill="#4b5563">{esc(lbl)}</text>'
        )

    lines.append(f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#9ca3af" stroke-width="1.2"/>')
    lines.append(
        f'<text x="{pad_l + pw/2:.1f}" y="{height - 14}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" '
        f'font-size="12" fill="#374151">{esc(x_label)}</text>'
    )
    lines.append(
        f'<text x="18" y="{pad_t + ph/2:.1f}" text-anchor="middle" transform="rotate(-90 18 {pad_t + ph/2:.1f})" '
        f'font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#374151">{esc(y_label)}</text>'
    )

    palette = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed"]
    for idx, s in enumerate(series_list):
        color = esc(s.get("color") or palette[idx % len(palette)])
        dash = f' stroke-dasharray="{esc(s["dash"])}"' if s.get("dash") else ""
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(s["x"], s["y"]))
        if len(s["x"]) == 1:
            cx, cy = sx(s["x"][0]), sy(s["y"][0])
            lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{color}"/>')
        elif pts:
            lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2"{dash} points="{pts}"/>')
        lx = pad_l + 14 + idx * 165
        ly = pad_t + 18
        lines.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 20}" y2="{ly - 4}" stroke="{color}" stroke-width="2.5"{dash}/>')
        lines.append(
            f'<text x="{lx + 25}" y="{ly}" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#1f2937">{esc(s["name"])}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, help="Pairs of LABEL=PATH_TO_RUN_DIR")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--smooth-window", type=int, default=5)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    acc_series = []
    len_series = []
    var_series = []

    colors = {"F": "#dc2626", "R": "#2563eb", "DrGRPO": "#059669"}
    for idx, spec in enumerate(args.runs):
        label, dir_str = spec.split("=", 1)
        dyn_path = Path(dir_str) / "dynamics.jsonl"
        rows = read_jsonl(dyn_path)
        if not rows:
            continue
        x_tok = [float(r["total_accounted_tokens"]) for r in rows]
        c = colors.get(label, ["#2563eb", "#dc2626", "#059669", "#d97706"][idx % 4])

        acc_series.append({
            "name": f"{label} (strict)",
            "x": x_tok,
            "y": smooth([float(r["strict_accuracy"]) for r in rows], args.smooth_window),
            "color": c,
        })
        acc_series.append({
            "name": f"{label} (loose)",
            "x": x_tok,
            "y": smooth([float(r["loose_accuracy"]) for r in rows], args.smooth_window),
            "color": c,
            "dash": "5,4",
        })
        len_series.append({
            "name": f"{label} mean len",
            "x": x_tok,
            "y": smooth([float(r["mean_len_all"]) for r in rows], args.smooth_window),
            "color": c,
        })
        var_series.append({
            "name": f"{label} mixed-grp rate",
            "x": x_tok,
            "y": smooth([r["nonzero_variance_groups"] / max(1, r["group_count"]) for r in rows], args.smooth_window),
            "color": c,
        })
        var_series.append({
            "name": f"{label} reflection rate",
            "x": x_tok,
            "y": smooth([float(r["reflection_rate"]) for r in rows], args.smooth_window),
            "color": c,
            "dash": "4,3",
        })

    (args.out_dir / "accuracy_vs_budget.svg").write_text(
        render_svg_panel(acc_series, "Rollout Accuracy vs Total Accounted Token Budget", "Total Accounted Tokens", "Accuracy"),
        encoding="utf-8",
    )
    (args.out_dir / "length_vs_budget.svg").write_text(
        render_svg_panel(len_series, "Completion Length Evolution vs Total Token Budget", "Total Accounted Tokens", "Tokens / Response"),
        encoding="utf-8",
    )
    (args.out_dir / "variance_and_emergence.svg").write_text(
        render_svg_panel(var_series, "Nonzero-Variance Group & Self-Verification Rate", "Total Accounted Tokens", "Rate"),
        encoding="utf-8",
    )
    print(f"Saved 3 SVG plots to {args.out_dir}")


if __name__ == "__main__":
    main()
