"""Draw the README's banner and benchmark chart as static SVG (light and dark variants).

Development-only. Run with ``python -I tools/docs/make_readme_charts.py``; it writes
``docs/assets/{banner,speedup}-{light,dark}.svg``. No third-party packages.

The timings are the round 4 benchmark (main at 02931a5, 2026-12-13), median of 5 end-to-end
``m.solve()`` calls on an AMD Ryzen 7 5700X, Windows 11; see docs/guide/performance.md for the
method. Update ``CURATED`` and the caption together when the benchmark is re-run.
"""

from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "docs" / "assets"

# (model, IMODE label, GEKKO-RS ms, APMonitor ms): median wall time of m.solve().
CURATED = [
    ("hs71", "steady state", 0.489, 54.5),
    ("rosenbrock n=10", "steady state", 0.730, 57.7),
    ("bratu n=100", "IMODE 1", 1.77, 91.4),
    ("constrained n=100", "steady state", 5.95, 163.5),
    ("bratu n=1000", "IMODE 1", 13.4, 407.4),
    ("constrained n=1000", "steady state", 55.9, 1286.2),
    ("rosenbrock n=100", "steady state", 11.1, 153.9),
    ("cstr 201 pts", "IMODE 4", 14.9, 109.2),
    ("cstr 1001 pts", "IMODE 4", 77.1, 524.3),
    ("van der Pol 101 pts", "IMODE 4", 28.2, 139.9),
    ("van der Pol 501 pts", "IMODE 4", 143.3, 486.0),
    ("tank MPC 41 pts", "IMODE 6", 3.34, 73.2),
    ("tank MPC 201 pts", "IMODE 6", 15.2, 201.1),
    ("Luus 51 pts", "IMODE 6", 4.31, 83.3),
    ("Luus 401 pts", "IMODE 6", 34.0, 377.9),
]

THEMES = {
    "light": {
        "ink": "#191919",
        "ink2": "#666666",
        "grid": "#e1e4e8",
        "bar": "#257de0",
        "accent": "#1b64be",
    },
    "dark": {
        "ink": "#efefef",
        "ink2": "#9c9c9c",
        "grid": "#30363d",
        "bar": "#338ced",
        "accent": "#84b9f3",
    },
}
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def speedup_svg(t: dict) -> str:
    rows = sorted(CURATED, key=lambda r: r[3] / r[2], reverse=True)
    w, left, right, top, row_h, bar_h = 820, 250, 70, 64, 26, 14
    plot_w = w - left - right
    h = top + row_h * len(rows) + 66
    xmax = 120.0
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" font-family="{FONT}" role="img" '
        'aria-labelledby="t d">',
        '<title id="t">GEKKO-RS speedup over APMonitor</title>',
        '<desc id="d">Median end-to-end m.solve() time, APMonitor divided by GEKKO-RS, '
        "on 15 benchmark models. Higher is faster.</desc>",
        f'<text x="0" y="22" font-size="17" font-weight="600" fill="{t["ink"]}">'
        "End-to-end speedup over APMonitor</text>",
        f'<text x="0" y="44" font-size="12.5" fill="{t["ink2"]}">'
        "APMonitor time ÷ GEKKO-RS time for one m.solve() call, median of 5 runs. "
        "Higher is faster.</text>",
    ]
    for tick in range(0, int(xmax) + 1, 20):
        x = left + plot_w * tick / xmax
        out.append(
            f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" '
            f'y2="{top + row_h * len(rows)}" stroke="{t["grid"]}" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{x:.1f}" y="{top + row_h * len(rows) + 18}" font-size="11.5" '
            f'fill="{t["ink2"]}" text-anchor="middle">{tick}×</text>'
        )
    for i, (name, mode, rust, apm) in enumerate(rows):
        s = apm / rust
        y = top + i * row_h
        bw = max(plot_w * min(s, xmax) / xmax, 4)
        out.append(
            f'<text x="{left - 12}" y="{y + bar_h - 2}" font-size="13" fill="{t["ink"]}" '
            f'text-anchor="end">{esc(name)} <tspan fill="{t["ink2"]}" font-size="11.5">'
            f"· {esc(mode)}</tspan></text>"
        )
        out.append(
            f'<rect x="{left}" y="{y}" width="{bw:.1f}" height="{bar_h}" rx="3" '
            f'fill="{t["bar"]}"><title>{esc(name)}: {rust:g} ms vs {apm:g} ms</title></rect>'
        )
        out.append(
            f'<text x="{left + bw + 6:.1f}" y="{y + bar_h - 2}" font-size="12.5" '
            f'font-weight="600" fill="{t["ink"]}">{s:.0f}×</text>'
        )
    out.append(
        f'<text x="0" y="{h - 24}" font-size="11" fill="{t["ink2"]}">'
        "Benchmark of 2026-12-13 · AMD Ryzen 7 5700X, Windows 11 · gekko 1.3.3, APMonitor "
        "1.0.3 (IPOPT with MA27), local mode</text>"
    )
    out.append(
        f'<text x="0" y="{h - 8}" font-size="11" fill="{t["ink2"]}">'
        "Times include model export, solve and result load-back. Objectives agree to 6+ "
        "significant figures on every model.</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def banner_svg(t: dict) -> str:
    w, h = 820, 150
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="{FONT}" role="img" aria-label="GEKKO-RS">
<g transform="translate(250,34)">
  <rect x="0" y="0" width="60" height="60" rx="14" fill="{t['bar']}"/>
  <path d="M14 42 L24 24 L33 36 L46 16" fill="none" stroke="#ffffff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="46" cy="16" r="4.5" fill="#ffffff"/>
</g>
<text x="326" y="80" font-size="48" font-weight="700" letter-spacing="1" fill="{t['ink']}">GEKKO<tspan fill="{t['accent']}">-RS</tspan></text>
<text x="{w / 2}" y="128" font-size="17" fill="{t['ink2']}" text-anchor="middle">A Rust-native solver backend for Python GEKKO · no APMonitor, no server</text>
</svg>
"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, t in THEMES.items():
        (OUT / f"speedup-{name}.svg").write_text(speedup_svg(t), encoding="utf-8")
        (OUT / f"banner-{name}.svg").write_text(banner_svg(t), encoding="utf-8")
    print(f"wrote 4 files to {OUT}")


if __name__ == "__main__":
    main()
