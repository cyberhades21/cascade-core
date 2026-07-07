"""
Chart rendering for PDF reports — matplotlib (Agg backend) → embedded base64 PNG.

Each function takes report data already present in the report dict (no new
simulation logic) and returns a base64-encoded PNG string ready for
``<img src="data:image/png;base64,...">`` in a Jinja2 template. WeasyPrint
renders these natively since they're static images, not JS-driven canvases.

Brand-styled: terracotta accent (#E85D24), the same severity palette used
throughout pdf_styles.css, mono-ish tick labels. Charts sit ABOVE their
existing table in the templates — the table stays the data-of-record.

Every function is defensive: given empty/malformed input it returns None
rather than raising, so a template can simply do ``{% if chart %}``.
"""

from __future__ import annotations

import base64
import io

# matplotlib ships in the optional [pdf] extra. Without it every chart
# function returns None and the PDF templates simply omit the figures.
try:
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.colors  # noqa: E402
    import matplotlib.pyplot as plt  # noqa: E402

    _HAVE_MPL = True
except ImportError:  # pragma: no cover - depends on install extras
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
    _HAVE_MPL = False

# ── Brand palette (matches pdf_styles.css) ─────────────────────────────────────

_ACCENT = "#E85D24"
_INK = "#141218"
_MUTED = "#494551"
_DIM = "#948e9c"
_GRID = "#ece8ef"

_SEVERITY_COLOR = {
    "CRITICAL": "#FF3B30",
    "HIGH": "#E85D24",
    "ELEVATED": "#FFCC00",
    "LOW": "#3B8BD4",
}

if _HAVE_MPL:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9,
        "text.color": _INK,
        "axes.edgecolor": _GRID,
        "axes.labelcolor": _MUTED,
        "xtick.color": _MUTED,
        "ytick.color": _MUTED,
        "axes.grid": True,
        "grid.color": _GRID,
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def _fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _severity_color(severity: str) -> str:
    return _SEVERITY_COLOR.get(str(severity or "").upper(), _DIM)


def segment_sentiment_bar(segment_heatmap: list[dict] | None, limit: int = 20) -> str | None:
    """Sorted horizontal bars, one per segment, colored by stability level."""
    if not _HAVE_MPL:
        return None
    segments = [d for d in (segment_heatmap or []) if d.get("name")]
    if not segments:
        return None

    segments = sorted(segments, key=lambda d: float(d.get("sentiment", 0) or 0))[:limit]
    names = [d.get("name", "") for d in segments]
    values = [float(d.get("sentiment", 0) or 0) for d in segments]
    colors = [_severity_color(d.get("stability_level")) for d in segments]

    height = max(2.5, 0.32 * len(segments))
    fig, ax = plt.subplots(figsize=(6.5, height))
    y_pos = range(len(names))
    ax.barh(y_pos, values, color=colors, height=0.65, zorder=3)
    ax.axvline(0, color=_INK, linewidth=0.8, zorder=2)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(names, fontsize=7.5)
    ax.set_xlabel("Sentiment (−1 to +1)", fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(left=False)
    fig.tight_layout()
    return _fig_to_base64(fig)


# ── High-variance agents — diverging tornado chart ──────────────────────────────

def high_variance_tornado(high_variance_agents: list[dict] | None, limit: int = 15) -> str | None:
    """0-centered diverging bars: pre→post shift per agent, up vs down colored."""
    if not _HAVE_MPL:
        return None
    agents = [a for a in (high_variance_agents or []) if a.get("demographic")]
    if not agents:
        return None

    agents = agents[:limit]
    names = [a.get("demographic", "") for a in agents]
    # trend 'up' -> positive shift, 'down' -> negative — signed magnitude of the delta.
    deltas = [
        (float(a.get("post_simulation_score", 0) or 0) - float(a.get("pre_simulation_score", 0) or 0))
        if a.get("trend") == "up" else
        -(float(a.get("pre_simulation_score", 0) or 0) - float(a.get("post_simulation_score", 0) or 0))
        for a in agents
    ]
    # Fall back to a simple signed magnitude from trend if pre/post are equal (shouldn't
    # happen given the >=0.15 threshold that populates this list, but stay defensive).
    deltas = [
        d if d != 0 else (0.2 if a.get("trend") == "up" else -0.2)
        for d, a in zip(deltas, agents)
    ]
    colors = ["#3B8BD4" if d >= 0 else _ACCENT for d in deltas]

    height = max(2.5, 0.32 * len(agents))
    fig, ax = plt.subplots(figsize=(6.5, height))
    y_pos = range(len(names))
    ax.barh(y_pos, deltas, color=colors, height=0.65, zorder=3)
    ax.axvline(0, color=_INK, linewidth=0.8, zorder=2)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(names, fontsize=7.5)
    ax.set_xlabel("Sentiment shift (pre → post)", fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(left=False)
    fig.tight_layout()
    return _fig_to_base64(fig)


# ── Fault-line severity — ranked horizontal bar ─────────────────────────────────

def fault_line_severity_bar(fault_lines: list[dict] | None, limit: int = 12) -> str | None:
    """Ranked 0-10 severity bars, one per fault line, colored by severity band."""
    if not _HAVE_MPL:
        return None
    lines = [fl for fl in (fault_lines or []) if fl.get("title")]
    if not lines:
        return None

    lines = lines[:limit]  # already sorted by severity_index desc upstream
    titles = [str(fl.get("title", ""))[:40] for fl in lines]
    values = [float(fl.get("severity_index", 0) or 0) for fl in lines]
    colors = [_severity_color(fl.get("severity")) for fl in lines]

    height = max(2.2, 0.34 * len(lines))
    fig, ax = plt.subplots(figsize=(6.5, height))
    y_pos = list(range(len(titles)))[::-1]  # highest severity at top
    ax.barh(y_pos, values, color=colors, height=0.6, zorder=3)
    ax.set_xlim(0, 10)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(titles, fontsize=7.5)
    ax.set_xlabel("Severity (0–10)", fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(left=False)
    fig.tight_layout()
    return _fig_to_base64(fig)


# ── District x scenario severity matrix ─────────────────────────────────────────

_STABILITY_ORDER = {"CRITICAL": 4, "HIGH": 3, "ELEVATED": 2, "LOW": 1}
_STABILITY_SCORE = {"CRITICAL": 1.0, "HIGH": 0.7, "ELEVATED": 0.4, "LOW": 0.1}
_MATRIX_CMAP = (
    matplotlib.colors.LinearSegmentedColormap.from_list(
        "cascade_severity", ["#E9F4FC", "#3B8BD4", "#FFCC00", "#E85D24", "#FF3B30"],
    )
    if _HAVE_MPL else None
)


def segment_scenario_matrix(
    scenarios: list[dict], scenario_label: str = "Turn", limit_segments: int = 20,
) -> str | None:
    """Color-banded severity grid: segments (rows) x scenarios (columns).

    ``scenarios`` is a list of ``{"label": str, "segment_heatmap": [...]}`` —
    e.g. War Room turns (label="T1","T2",...) or Vulnerability Scan attacks
    (label=attack angle/index). Each segment_heatmap entry needs ``name`` and
    ``stability_level``. Cell color = severity band (LOW..CRITICAL); this is
    the WEF/TCFD-style multi-scenario risk table, built from data that already
    exists per scenario (no new simulation logic) rather than a single run.
    """
    if not _HAVE_MPL:
        return None
    scenarios = [s for s in (scenarios or []) if s.get("segment_heatmap")]
    if len(scenarios) < 2:
        # A matrix needs >=2 columns to be worth more than the single-scenario
        # segment bar chart already shown elsewhere.
        return None

    # Union of segment names across all scenarios, ranked by worst observed severity.
    worst_rank: dict[str, int] = {}
    segment_scores: dict[str, dict[int, float]] = {}
    for col, s in enumerate(scenarios):
        for d in s["segment_heatmap"]:
            name = d.get("name")
            if not name:
                continue
            level = str(d.get("stability_level", "")).upper()
            score = _STABILITY_SCORE.get(level)
            if score is None:
                continue
            segment_scores.setdefault(name, {})[col] = score
            worst_rank[name] = max(worst_rank.get(name, 0), _STABILITY_ORDER.get(level, 0))

    if not segment_scores:
        return None

    names = sorted(segment_scores.keys(), key=lambda n: worst_rank.get(n, 0), reverse=True)[:limit_segments]
    n_cols = len(scenarios)
    grid = [[segment_scores.get(name, {}).get(c, float("nan")) for c in range(n_cols)] for name in names]

    import numpy as np
    arr = np.array(grid, dtype=float)

    fig_h = max(2.4, 0.32 * len(names))
    fig_w = max(4.0, 0.9 * n_cols + 2.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    masked = np.ma.masked_invalid(arr)
    im = ax.imshow(masked, cmap=_MATRIX_CMAP, vmin=0, vmax=1, aspect="auto")
    im.cmap.set_bad(color="#f5f4f6")

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([s.get("label", f"{scenario_label} {i+1}") for i, s in enumerate(scenarios)], fontsize=7.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7.5)
    ax.tick_params(top=False, bottom=True, left=False, right=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(names), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.grid(which="major", visible=False)

    fig.tight_layout()
    return _fig_to_base64(fig)
