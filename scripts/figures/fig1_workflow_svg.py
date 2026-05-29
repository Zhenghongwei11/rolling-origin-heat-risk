#!/usr/bin/env python3
from __future__ import annotations

"""
Deterministic SVG generator for Figure 1 (workflow schematic).
Updated: v3.4 Comparator Hardening Release.
Fixes: Explicitly represents the post-review hardening analyses in the workflow.
"""

from dataclasses import dataclass
from html import escape


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    w: int
    h: int
    title: str
    lines: list[str]
    accent: str
    icon_path: str


def _tspan_lines(lines: list[str], x: int, y: int, line_h: int) -> str:
    out = []
    cur_y = y
    for i, line in enumerate(lines):
        out.append(f'<tspan x="{x}" y="{cur_y}">{escape(line)}</tspan>')
        cur_y += line_h
    return "".join(out)


def build_svg() -> str:
    # Canvas - Standard Journal Width (1280px)
    W, H = 1280, 640

    # High-Tier Scientific Palette
    pal = {
        "bg": "#ffffff",
        "text": "#0f172a",
        "text_sub": "#475569",
        "border": "#cbd5e1",
        "foundation_bg": "#f8fafc",
        "steps": ["#1e3a8a", "#0d9488", "#4338ca", "#059669", "#ea580c"]
    }

    # SVG Path Icons
    icons = {
        "data": "M4 7v10c0 1.1.9 2 2 2h12c1.1 0 2-.9 2-2V7c0-1.1-.9-2-2-2H6c-1.1 0-2 .9-2 2zm14 0v10H6V7h12zM9 13v2h6v-2H9z",
        "feat": "M19.14 12.94c.04-.3.06-.61.06-.94 0-.32-.02-.64-.07-.94l2.03-1.58c.18-.14.23-.41.12-.61l-1.92-3.32c-.12-.22-.37-.29-.59-.22l-2.39.96c-.5-.38-1.03-.7-1.62-.94l-.36-2.54c-.04-.24-.24-.41-.48-.41h-3.84c-.24 0-.43.17-.47.41l-.36 2.54c-.59.24-1.13.57-1.62.94l-2.39-.96c-.22-.08-.47 0-.59.22L2.74 8.87c-.12.21-.08.47.12.61l2.03 1.58c-.05.3-.09.63-.09.94s.02.64.07.94l-2.03 1.58c-.18.14-.23.41-.12.61l1.92 3.32c.12.22.37.29.59.22l2.39-.96c.5.38 1.03.7 1.62.94l.36 2.54c.05.24.24.41.48.41h3.84c.24 0 .44-.17.47-.41l.36-2.54c.59-.24 1.13-.56 1.62-.94l2.39.96c.22.08.47 0 .59-.22l1.92-3.32c.12-.22.07-.47-.12-.61l-2.01-1.58zM12 15.6c-1.98 0-3.6-1.62-3.6-3.6s1.62-3.6 3.6-3.6 3.6 1.62 3.6 3.6-1.62 3.6-3.6 3.6z",
        "model": "M19 3H5c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h14c1.1 0 2-.9 2-2V5c0-1.1-.9-2-2-2zM9 17H7v-7h2v7zm4 0h-2V7h2v10zm4 0h-2v-4h2v4z",
        "eval": "M12 1L3 5v6c0 5.55 3.84 10.74 9 12 5.16-1.26 9-6.45 9-12V5l-9-4zm-2 16l-4-4 1.41-1.41L10 14.17l6.59-6.59L18 9l-8 8z",
        "dec": "M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm1 15h-2v-2h2v2zm0-4h-2V7h2v6z"
    }

    # Tight Layout Geometry
    box_w, box_h = 215, 240
    gap = 25
    left = 45
    top_y = 40 # Lowered starting position since title is gone
    xs = [left + i * (box_w + gap) for i in range(5)]

    steps = [
        Box(
            xs[0],
            top_y,
            box_w,
            box_h,
            "1. Data retrieval",
            [
                "CDC WONDER mortality",
                "ICD-10: X30 (heat-related)",
                "Age group: ≥65 years",
                "1999–2024 (weekly; MMWR 18–39)",
                "NOAA GHCN-D: daily TMAX/TMIN",
                "6 stations; fixed population weights",
            ],
            pal["steps"][0],
            icons["data"],
        ),
        Box(
            xs[1],
            top_y,
            box_w,
            box_h,
            "2. Signal synthesis",
            [
                "Temporal alignment (MMWR weeks)",
                "Population-weighted composite",
                "Climate signals:",
                "• HIP (0.7·TMAX + 0.3·TMIN)",
                "• CDD-90, NCN, APD",
            ],
            pal["steps"][1],
            icons["feat"],
        ),
        Box(
            xs[2],
            top_y,
            box_w,
            box_h,
            "3. Prediction engine",
            [
                "Baseline: harmonic seasonality",
                "Primary: ridge + climate signals",
                "Hardening comparators:",
                "• AR seasonal ridge",
                "• Poisson offset; quadratic DL",
                "Mild regularization (prespecified)",
            ],
            pal["steps"][2],
            icons["model"],
        ),
        Box(
            xs[3],
            top_y,
            box_w,
            box_h,
            "4. Skill evaluation",
            [
                "Leakage-safe rolling origin",
                "Expanding window; min train = 40",
                "Horizons: 1–3 weeks",
                "Metric: paired ΔMAE",
                "Moving-block bootstrap 95% CI",
            ],
            pal["steps"][3],
            icons["eval"],
        ),
        Box(
            xs[4],
            top_y,
            box_w,
            box_h,
            "5. Decision layer (h=1)",
            [
                "Online threshold calibration",
                "(training-window only)",
                "Event: top-quantile week",
                "(primary q=90%; varied 85–95%)",
                "Policies: hazard-only vs health-risk",
                "Objective: expected cost",
            ],
            pal["steps"][4],
            icons["dec"],
        ),
    ]

    def render_box(b: Box) -> str:
        icon_bg_s = 40
        pad = 16
        return f"""
    <g>
      <rect x="{b.x}" y="{b.y}" width="{b.w}" height="{b.h}" rx="10" fill="{pal['bg']}" stroke="{pal['border']}" stroke-width="1"/>
      <rect x="{b.x}" y="{b.y}" width="{b.w}" height="6" rx="3" fill="{b.accent}"/>
      <rect x="{b.x+pad}" y="{b.y+20}" width="{icon_bg_s}" height="{icon_bg_s}" rx="8" fill="{b.accent}" fill-opacity="0.1"/>
      <path d="{b.icon_path}" transform="translate({b.x+pad+8}, {b.y+28}) scale(1.0)" fill="{b.accent}"/>
      <text x="{b.x+pad}" y="{b.y+85}" fill="{pal['text']}" font-size="15" font-weight="700">{escape(b.title)}</text>
      <text x="{b.x+pad}" y="{b.y+115}" fill="{pal['text_sub']}" font-size="13" line-height="22">
        {_tspan_lines(b.lines, b.x+pad, b.y+115, 22)}
      </text>
    </g>"""

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>text { font-family: 'Helvetica Neue', Arial, sans-serif; }</style>",
        f'<rect width="{W}" height="{H}" fill="{pal["bg"]}"/>',
    ]

    # Flow arrows
    y_mid = top_y + box_h // 2
    for i in range(4):
        x_start = steps[i].x + box_w + 3
        x_end = steps[i+1].x - 3
        parts.append(f'<line x1="{x_start}" y1="{y_mid}" x2="{x_end}" y2="{y_mid}" stroke="{pal["border"]}" stroke-width="1.5" stroke-dasharray="4 2"/>')
        parts.append(f'<path d="M{x_end-8} {y_mid-4} L{x_end} {y_mid} L{x_end-8} {y_mid+4}" fill="{pal["border"]}"/>')

    for b in steps:
        parts.append(render_box(b))

    # Sensitivity/Robustness Layer - Compact
    sens_y = 330
    sens_w = W - 2 * left
    sens_h = 240
    parts.append(f'<rect x="{left}" y="{sens_y}" width="{sens_w}" height="{sens_h}" rx="14" fill="{pal["foundation_bg"]}" stroke="{pal["border"]}" stroke-width="1" stroke-dasharray="8 4"/>')
    parts.append(f'<text x="{left+25}" y="{sens_y+35}" fill="{pal["text"]}" font-size="18" font-weight="800">Robustness and sensitivity analyses</text>')
    
    sub_w, sub_h = 218, 90
    sub_x0 = left + 25
    sub_y = sens_y + 65
    sub_gap = 18
    checks = [
        ("Model hardening", "AR ridge; Poisson offset;\nquadratic distributed lag.", pal["steps"][2]),
        ("Station weighting", "Equal-weight composite\nvs population-weighted.", pal["steps"][0]),
        ("Station robustness", "Leave-one-station-out\nstation composites.", pal["steps"][1]),
        ("Predictor noise", "Noise perturbation\n(0.25–0.50 SD).", pal["steps"][3]),
        ("Event / time window", "85–95% event threshold;\nrestrict to 1999–2020.", pal["steps"][4]),
    ]
    for i, (t1, t2, color) in enumerate(checks):
        sx = sub_x0 + i * (sub_w + sub_gap)
        parts.append(f'<rect x="{sx}" y="{sub_y}" width="{sub_w}" height="{sub_h}" rx="10" fill="#ffffff" stroke="{pal["border"]}" stroke-width="0.8"/>')
        parts.append(f'<rect x="{sx}" y="{sub_y}" width="5" height="{sub_h}" rx="2" fill="{color}"/>')
        parts.append(f'<text x="{sx+15}" y="{sub_y+32}" fill="{pal["text"]}" font-size="14" font-weight="700">{escape(t1)}</text>')
        # multi-line for mini-cards
        lines = t2.split('\n')
        for j, line in enumerate(lines):
            parts.append(f'<text x="{sx+15}" y="{sub_y+55+j*22}" fill="{pal["text_sub"]}" font-size="12">{escape(line)}</text>')

    # Meta
    # (Footer removed per user request)

    parts.append("</svg>")
    return "\n".join(parts)


if __name__ == "__main__":
    print(build_svg())
