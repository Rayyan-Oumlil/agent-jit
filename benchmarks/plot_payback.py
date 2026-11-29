"""The payback chart: cumulative net tokens (compile cost included) against episode number.

    python benchmarks/plot_payback.py [results.json ...] --out docs/payback-haiku.svg

Reads the JSON files written by ``support_desk_eval.py`` and draws one panel per file, plain agent
against agent-jit. Pure standard library (writes SVG), so no plotting package is needed.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

W, H, PAD_L, PAD_R, PAD_T, PAD_B = 330, 260, 52, 14, 34, 40
COLORS = {"plain": "#6b7280", "jit": "#2563eb"}


def series(report: dict[str, Any], system: str) -> list[int]:
    run = next(r for r in report["runs"] if r["system"] == system)
    curve: list[int] = run["cumulative_net_tokens"]
    return curve


def panel(report: dict[str, Any], x0: int, ymax: int) -> str:
    n = len(series(report, "plain"))
    plot_w, plot_h = W - PAD_L - PAD_R, H - PAD_T - PAD_B

    def xy(i: int, v: int) -> str:
        return (
            f"{x0 + PAD_L + plot_w * i / max(n - 1, 1):.1f},{PAD_T + plot_h * (1 - v / ymax):.1f}"
        )

    parts = [
        f'<text x="{x0 + PAD_L}" y="20" font-size="12" font-weight="600">'
        f"{report['meta']['model']}, seed {report['meta']['seed']}</text>",
        f'<line x1="{x0 + PAD_L}" y1="{PAD_T + plot_h}" x2="{x0 + PAD_L + plot_w}" '
        f'y2="{PAD_T + plot_h}" stroke="#9ca3af"/>',
        f'<line x1="{x0 + PAD_L}" y1="{PAD_T}" x2="{x0 + PAD_L}" y2="{PAD_T + plot_h}" '
        'stroke="#9ca3af"/>',
    ]
    for frac in (0, 0.5, 1):
        value = int(ymax * frac)
        y = PAD_T + plot_h * (1 - frac)
        parts.append(
            f'<text x="{x0 + PAD_L - 6}" y="{y + 4:.0f}" font-size="10" text-anchor="end">'
            f"{value // 1000}k</text>"
        )
    for tick in (1, n // 2, n):
        x = x0 + PAD_L + plot_w * (tick - 1) / max(n - 1, 1)
        parts.append(
            f'<text x="{x:.0f}" y="{PAD_T + plot_h + 14}" font-size="10" text-anchor="middle">'
            f"{tick}</text>"
        )
    parts.append(
        f'<text x="{x0 + PAD_L + plot_w / 2}" y="{H - 8}" font-size="10" text-anchor="middle">'
        "episode</text>"
    )
    for system in ("plain", "jit"):
        points = " ".join(xy(i, v) for i, v in enumerate(series(report, system)))
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{COLORS[system]}" stroke-width="2"/>'
        )
    last = {s: series(report, s)[-1] for s in COLORS}
    parts.append(
        f'<text x="{x0 + PAD_L + plot_w}" y="{PAD_T + 12}" font-size="10" text-anchor="end">'
        f"end: plain {last['plain']:,} / jit {last['jit']:,}</text>"
    )
    return "\n".join(parts)


def render(reports: list[dict[str, Any]]) -> str:
    ymax = max(max(series(r, s)[-1] for s in COLORS) for r in reports)
    ymax = (ymax // 10_000 + 1) * 10_000
    width = W * len(reports)
    body = "\n".join(panel(r, i * W, ymax) for i, r in enumerate(reports))
    legend = (
        f'<rect x="{PAD_L}" y="{H + 6}" width="12" height="3" fill="{COLORS["plain"]}"/>'
        f'<text x="{PAD_L + 18}" y="{H + 11}" font-size="11">plain agent</text>'
        f'<rect x="{PAD_L + 100}" y="{H + 6}" width="12" height="3" fill="{COLORS["jit"]}"/>'
        f'<text x="{PAD_L + 118}" y="{H + 11}" font-size="11">agent-jit (compile cost included)'
        "</text>"
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{H + 20}" '
        f'viewBox="0 0 {width} {H + 20}" font-family="sans-serif">\n'
        f'<rect width="{width}" height="{H + 20}" fill="white"/>\n{body}\n{legend}\n</svg>\n'
    )


def main() -> None:
    results = pathlib.Path(__file__).parent / "results"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "files",
        nargs="*",
        default=[str(results / f"support_desk_haiku_seed{s}.json") for s in (11, 12, 13)],
    )
    parser.add_argument("--out", default="docs/payback-haiku.svg")
    args = parser.parse_args()
    reports = [json.loads(pathlib.Path(f).read_text(encoding="utf-8")) for f in args.files]
    out = pathlib.Path(args.out)
    out.write_text(render(reports), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
