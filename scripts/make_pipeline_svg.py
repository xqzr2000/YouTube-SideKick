"""Draw the README's animated pipeline diagram: docs/img/pipeline-light.svg and -dark.svg.

The counts are medians over the owner's real computes (``scripts/pipeline_funnel.py`` prints
them from ``~/.sidekick/sidekick.db``). Update ``COUNTS`` and ``FOOTNOTE`` from its output, then
run ``uv run python scripts/make_pipeline_svg.py``.

The SVG animates with CSS only (GitHub shows SVGs as images, so no scripts run). A reader who
asks for reduced motion sees the finished diagram, still.
"""

from __future__ import annotations

from pathlib import Path

# Medians over 37 full computes, 2026-11-06 to 2026-12-14 (scripts/pipeline_funnel.py).
COUNTS = [33, 30, 30, 28, 10]
FOOTNOTE = (
    "Median of 37 real computes (2026-11-06 to 2026-12-14), about 70 s each. "
    "Search rounds 2-3 never ran: round 1 always left more than 10 videos."
)
STAGES = [
    ("Collect", "up-next lists + 1 search", "about 20 + 13 videos"),
    ("Hard filters", "Shorts, live, length,", "your rules, past dislikes"),
    ("Enrich", "details for the best 25:", "views, sponsors, language"),
    ("Soft filters", "near a Don't-show line,", "clickbait, promo"),
    ("Rank", "v0 score: topic, similarity", "to this video, interests"),
]
UNITS = ["videos", "left", "left", "left", "shown"]

THEMES = {
    # Text inks and the series blue from the dataviz reference palette; surfaces match
    # GitHub's light and dark page backgrounds.
    "light": dict(
        surface="#ffffff",
        card="#f6f8fa",
        border="#d0d7de",
        text="#1f2328",
        muted="#59636e",
        accent="#257de0",
        track="#d0d7de",
    ),
    "dark": dict(
        surface="#0d1117",
        card="#161b22",
        border="#30363d",
        text="#e6edf3",
        muted="#9198a1",
        accent="#338ced",
        track="#30363d",
    ),
}

W, H = 960, 352
COL_W, GAP, X0 = 176, 10, 15
CARD_Y, CARD_H = 52, 252
BASE_Y = 284  # bar baseline
BAR_W, BAR_MAX = 56, 88
T = 10.0  # loop length, seconds
STEP = 1.5  # seconds between stages
START = 0.4
END_HOLD = 9.0  # everything visible until here, then fades back


def pct(t: float) -> str:
    return f"{100 * t / T:.2f}%"


def col_x(i: int) -> float:
    return X0 + i * (COL_W + GAP)


def svg(theme: str) -> str:
    c = THEMES[theme]
    n = len(STAGES)
    css: list[str] = []
    body: list[str] = []
    cy = CARD_Y + 22  # connector line y (through the step numbers)

    # Moving dot: along the connector, pausing at each stage.
    stops = []
    for i in range(n):
        t = START + i * STEP
        dx = i * (COL_W + GAP)
        stops.append(f"{pct(t)} {{ transform: translateX({dx:.1f}px); opacity: 1; }}")
        if i < n - 1:
            stops.append(f"{pct(t + 0.5)} {{ transform: translateX({dx:.1f}px); opacity: 1; }}")
    last_x = (n - 1) * (COL_W + GAP)
    css.append(
        "@keyframes dot { 0% { transform: translateX(0); opacity: 0; } "
        + " ".join(stops)
        + f" {pct(END_HOLD)} {{ transform: translateX({last_x:.1f}px); opacity: 1; }}"
        + f" {pct(END_HOLD + 0.4)} {{ transform: translateX({last_x:.1f}px); opacity: 0; }}"
        + f" 100% {{ transform: translateX({last_x:.1f}px); opacity: 0; }} }}"
    )
    css.append(f".dot {{ animation: dot {T}s ease-in-out infinite; }}")

    for i, ((title, l1, l2), count, unit) in enumerate(zip(STAGES, COUNTS, UNITS, strict=True)):
        t = START + i * STEP
        x = col_x(i)
        mid = x + COL_W / 2
        h = BAR_MAX * count / max(COUNTS)
        final = i == n - 1
        # Reveal: bar grows, number fades in, when the dot arrives; all fade at the end.
        css.append(
            f"@keyframes grow{i} {{ 0%, {pct(t)} {{ transform: scaleY(0); }} "
            f"{pct(t + 0.6)}, {pct(END_HOLD)} {{ transform: scaleY(1); }} "
            f"{pct(END_HOLD + 0.5)}, 100% {{ transform: scaleY(0); }} }}"
        )
        css.append(
            f"@keyframes show{i} {{ 0%, {pct(t + 0.2)} {{ opacity: 0; }} "
            f"{pct(t + 0.7)}, {pct(END_HOLD)} {{ opacity: 1; }} "
            f"{pct(END_HOLD + 0.5)}, 100% {{ opacity: 0; }} }}"
        )
        # Highlight the card while the dot is on it (the last one stays lit).
        off = END_HOLD if final else t + STEP
        css.append(
            f"@keyframes lit{i} {{ 0%, {pct(max(t - 0.1, 0))} {{ stroke: {c['border']}; }} "
            f"{pct(t)}, {pct(off - 0.1)} {{ stroke: {c['accent']}; }} "
            f"{pct(off)}, 100% {{ stroke: {c['border']}; }} }}"
        )
        css.append(f".bar{i} {{ animation: grow{i} {T}s ease-out infinite; }}")
        css.append(f".num{i} {{ animation: show{i} {T}s linear infinite; }}")
        css.append(f".card{i} {{ animation: lit{i} {T}s linear infinite; }}")

        stroke = c["accent"] if final else c["border"]  # still image: the result is lit
        body.append(
            f'<rect class="card{i}" x="{x}" y="{CARD_Y}" width="{COL_W}" height="{CARD_H}" '
            f'rx="10" fill="{c["card"]}" stroke="{stroke}" stroke-width="2"/>'
        )
        body.append(
            f'<circle cx="{x + 22}" cy="{cy}" r="11" fill="{c["surface"]}" '
            f'stroke="{c["accent"]}" stroke-width="2"/>'
            f'<text x="{x + 22}" y="{cy + 4.5}" class="n">{i + 1}</text>'
        )
        body.append(f'<text x="{x + 42}" y="{cy + 5}" class="h">{title}</text>')
        body.append(f'<text x="{x + 14}" y="{cy + 32}" class="s">{l1}</text>')
        body.append(f'<text x="{x + 14}" y="{cy + 49}" class="s">{l2}</text>')
        # Count and bar (thin bar, 4px rounded top, anchored to the baseline).
        top = BASE_Y - h
        r = 4
        lx, rx = mid - BAR_W / 2, mid + BAR_W / 2
        path = (
            f"M{lx},{BASE_Y} V{top + r} Q{lx},{top} {lx + r},{top} "
            f"H{rx - r} Q{rx},{top} {rx},{top + r} V{BASE_Y} Z"
        )
        body.append(f'<path class="bar bar{i}" d="{path}" fill="{c["accent"]}"/>')
        body.append(
            f'<g class="num{i}"><text x="{mid}" y="{top - 22}" class="big">{count}</text>'
            f'<text x="{mid}" y="{top - 8}" class="u">{unit}</text></g>'
        )
        body.append(
            f'<line x1="{x + 14}" y1="{BASE_Y}" x2="{x + COL_W - 14}" y2="{BASE_Y}" '
            f'stroke="{c["track"]}" stroke-width="1"/>'
        )

    connector = (
        f'<line x1="{col_x(0) + COL_W / 2}" y1="{CARD_Y}" x2="{col_x(n - 1) + COL_W / 2}" '
        f'y2="{CARD_Y}" stroke="{c["border"]}" stroke-width="2"/>'
    )
    dot = (
        f'<circle class="dot" cx="{col_x(0) + COL_W / 2}" cy="{CARD_Y}" r="6" '
        f'fill="{c["accent"]}" stroke="{c["surface"]}" stroke-width="2" opacity="0"/>'
    )
    # A still reader gets no dot (opacity 0 outside the animation).
    style = f"""
text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }}
.t {{ font-size: 17px; font-weight: 600; fill: {c["text"]}; }}
.h {{ font-size: 15px; font-weight: 600; fill: {c["text"]}; }}
.n {{ font-size: 12px; font-weight: 700; fill: {c["accent"]}; text-anchor: middle; }}
.s {{ font-size: 12px; fill: {c["muted"]}; }}
.big {{ font-size: 24px; font-weight: 700; fill: {c["text"]}; text-anchor: middle; }}
.u {{ font-size: 11px; fill: {c["muted"]}; text-anchor: middle; }}
.f {{ font-size: 11.5px; fill: {c["muted"]}; }}
.bar {{ transform-box: fill-box; transform-origin: 50% 100%; }}
{chr(10).join(css)}
@media (prefers-reduced-motion: reduce) {{
  * {{ animation: none !important; }}
}}"""
    desc = (
        "One SideKick compute, median of 37 real computes: "
        + ", ".join(
            f"{t[0].lower()} {k} {u}" for t, k, u in zip(STAGES, COUNTS, UNITS, strict=True)
        )
        + "."
    )
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
        f'height="{H}" role="img" aria-labelledby="title desc">'
    )
    return f"""{head}
<title id="title">SideKick's pipeline: from about 33 candidate videos to 10 cards</title>
<desc id="desc">{desc}</desc>
<style>{style}
</style>
<rect width="{W}" height="{H}" rx="12" fill="{c["surface"]}"/>
<text x="{X0}" y="30" class="t">One compute, from the video you're watching to 10 cards</text>
{connector}
{chr(10).join(body)}
{dot}
<text x="{X0}" y="{H - 18}" class="f">{FOOTNOTE}</text>
</svg>
"""


def main() -> None:
    out = Path(__file__).resolve().parents[1] / "docs" / "img"
    out.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        (out / f"pipeline-{theme}.svg").write_text(svg(theme), encoding="utf-8")
        print(f"wrote {out / f'pipeline-{theme}.svg'}")


if __name__ == "__main__":
    main()
