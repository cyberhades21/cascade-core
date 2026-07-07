"""
PDF export for cascade simulation reports.

Three flavors, all rendered via Jinja2 → WeasyPrint:
  - summary       : 1-page brief (risk, top 3 fault lines, 3 actions). For WhatsApp.
  - comprehensive : 5-12 pages. Every panel from the web results page, no raw dump.
  - full          : 20-100+ pages. Comprehensive + appendix of every agent reaction
                    and every propagation edge. Forensic / offline review.

Activated via the GET /api/simulations/{sim_id}/export.pdf?flavor=... endpoint.

WeasyPrint requires GTK3 runtime on Windows. If the import fails, the endpoint
returns 503 with an actionable error rather than crashing the whole server.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from jinja2 import Environment, FileSystemLoader, select_autoescape

_TEMPLATES_DIR = Path(__file__).parent / "templates"
_STYLES_PATH = _TEMPLATES_DIR / "pdf_styles.css"


def _charts_enabled() -> bool:
    return os.getenv("CASCADE_PDF_CHARTS", "1").strip().lower() not in ("0", "false", "no", "off")


def _build_sim_charts(report: dict) -> dict:
    """One matplotlib PNG per chart type, all optional/defensive — a chart
    function returns None on empty/malformed input and the template just
    skips the <img> via {% if %}. Charts sit above their existing table;
    this never replaces or requires the table."""
    if not _charts_enabled():
        return {}
    try:
        from . import charts
        return {
            "segment_sentiment_bar": charts.segment_sentiment_bar(report.get("segment_heatmap")),
            "high_variance_tornado": charts.high_variance_tornado(report.get("high_variance_agents")),
            "fault_line_severity_bar": charts.fault_line_severity_bar(report.get("fault_lines")),
        }
    except Exception:
        # Chart rendering must never break a PDF export.
        return {}

_env = Environment(
    loader=FileSystemLoader(str(_TEMPLATES_DIR)),
    autoescape=select_autoescape(["html"]),
    trim_blocks=True,
    lstrip_blocks=True,
)

_FLAVOR_TEMPLATES = {
    "summary": "pdf_summary.html",
    "comprehensive": "pdf_comprehensive.html",
    "full": "pdf_full.html",
    "narrative": "pdf_narrative.html",
}

# Vulnerability Scan + War Room each get a 1-page brief + a multi-page full report.
_VULN_FLAVOR_TEMPLATES = {
    "brief": "pdf_vuln_brief.html",
    "full": "pdf_vuln_full.html",
}
_WAR_FLAVOR_TEMPLATES = {
    "brief": "pdf_war_brief.html",
    "full": "pdf_war_full.html",
}
_COUNCIL_FLAVOR_TEMPLATES = {
    "brief": "pdf_council_brief.html",
    "full": "pdf_council_full.html",
}

# Council verdict → shared severity palette (matches the UI risk colours).
_VERDICT_LEVEL = {"APPROVE": "LOW", "REVISE": "ELEVATED", "KILL": "CRITICAL"}


def _exposure_level(score: float) -> str:
    """Map a 0–100 exposure score to the shared severity palette (matches the UI)."""
    if score >= 70:
        return "CRITICAL"
    if score >= 45:
        return "HIGH"
    if score >= 20:
        return "ELEVATED"
    return "LOW"


def _load_styles() -> str:
    try:
        return _STYLES_PATH.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


def _template_meta() -> dict:
    """Branding + tier display names for the PDF templates, read from the active
    vertical's manifest. Falls back to library defaults so rendering a stored
    report never requires a resolvable vertical."""
    try:
        from cascade.vertical.context import get_vertical
        m = get_vertical().manifest
        return {
            "branding": {"product_name": m.branding.product_name, "subtitle": m.branding.subtitle},
            "tier_names": {f"{t.id:g}": t.display_name for t in m.tiers},
        }
    except Exception:
        return {
            "branding": {"product_name": "Cascade", "subtitle": "Structured simulation intelligence"},
            "tier_names": {},
        }


def _clean_issuing_entity(label: str) -> str:
    """Strip em-dash or parenthetical descriptors from a stored issuing-entity label.

    Handles labels that were stored before the display-map was fixed, e.g.:
      'Civil Voice — Citizen, Activist, Academic, Retired Official' → 'Civil Voice'
      'Northern Council (Ruling)' → 'Northern Council'
    """
    if not label:
        return label
    import re as _re
    # Cut at first ' — ', ' - ', or ' ('
    m = _re.search(r'\s[—\-–]\s|\s\(', label)
    if m:
        return label[:m.start()].strip()
    return label


def render_html(report: dict, flavor: Literal["summary", "comprehensive", "full"]) -> str:
    """Render the Jinja2 template for the given flavor, returning the full HTML."""
    template_name = _FLAVOR_TEMPLATES.get(flavor)
    if template_name is None:
        raise ValueError(f"Unknown flavor: {flavor!r}")
    template = _env.get_template(template_name)
    perspective = report.get("stimulus", {}).get("_perspective") or ""

    # Defensively clean the issuing entity label for reports stored before the
    # display-map fix — avoids 'CIVIL VOICE — CITIZEN, ACTIVIST...' in PDFs.
    report = dict(report)
    stimulus = dict(report.get("stimulus", {}))
    stimulus["issuing_entity"] = _clean_issuing_entity(stimulus.get("issuing_entity", ""))
    report["stimulus"] = stimulus

    # Charts only for the detailed flavors — the 1-page Quick Brief stays lean.
    charts_ctx = _build_sim_charts(report) if flavor in ("comprehensive", "full") else {}

    return template.render(
        report=report,
        perspective=perspective,
        styles_css=_load_styles(),
        charts=charts_ctx,
        **_template_meta(),
    )


def _html_to_pdf(html_text: str) -> bytes:
    """Convert rendered HTML to PDF bytes via WeasyPrint.

    Raises RuntimeError (not a bare ImportError/OSError) so callers can surface an
    actionable 503 instead of crashing the server when GTK3/WeasyPrint is missing.
    """
    try:
        from weasyprint import HTML  # type: ignore
    except OSError as exc:
        raise RuntimeError(
            "WeasyPrint requires GTK3 runtime. Install from "
            "https://github.com/tschoonj/GTK-for-Windows-Runtime-Environment-Installer/releases "
            f"then restart the server. Original error: {exc}"
        ) from exc
    except ImportError as exc:
        raise RuntimeError(f"WeasyPrint is not installed. Run `pip install weasyprint`. {exc}") from exc

    return HTML(string=html_text).write_pdf()


def render_pdf(report: dict, flavor: Literal["summary", "comprehensive", "full"]) -> bytes:
    """
    Render the report as a PDF and return the binary bytes.

    Raises:
      ValueError: unknown flavor.
      RuntimeError: WeasyPrint not importable (missing GTK3 on Windows).
    """
    return _html_to_pdf(render_html(report, flavor))


# ── Vulnerability Scan report ─────────────────────────────────────────────────

def _build_vuln_matrix_chart(report: dict) -> str | None:
    """Segment x attack severity matrix — only worth building for the full
    flavor (the brief stays a 1-page summary)."""
    if not _charts_enabled():
        return None
    try:
        from . import charts
        scenarios = [
            {"label": v.get("angle") or f"Attack {i+1}", "segment_heatmap": v.get("full_segment_heatmap") or []}
            for i, v in enumerate(report.get("vulnerabilities") or [])
        ]
        return charts.segment_scenario_matrix(scenarios, scenario_label="Attack")
    except Exception:
        return None


def render_vulnerability_html(report: dict, flavor: str, scan_id: str = "", generated: str = "") -> str:
    """Render the exposure report (vulnerability scan) as HTML for the given flavor."""
    template_name = _VULN_FLAVOR_TEMPLATES.get(flavor)
    if template_name is None:
        raise ValueError(f"Unknown vulnerability flavor: {flavor!r}")

    # Tag each vulnerability + the report headline with a severity level so the
    # templates stay free of threshold logic.
    report = dict(report)
    vulns = []
    for v in report.get("vulnerabilities") or []:
        v = dict(v)
        v["level"] = _exposure_level(float(v.get("exposure_score", 0)))
        vulns.append(v)
    report["vulnerabilities"] = vulns
    report["max_level"] = _exposure_level(float(report.get("max_exposure", 0)))
    if report.get("top_vulnerability"):
        tv = dict(report["top_vulnerability"])
        tv["level"] = _exposure_level(float(tv.get("exposure_score", 0)))
        report["top_vulnerability"] = tv

    matrix_chart = _build_vuln_matrix_chart(report) if flavor == "full" else None

    return _env.get_template(template_name).render(
        report=report, scan_id=scan_id, generated=generated, styles_css=_load_styles(),
        segment_matrix_chart=matrix_chart, **_template_meta(),
    )


def render_vulnerability_pdf(report: dict, flavor: str, scan_id: str = "", generated: str = "") -> bytes:
    """Render the exposure report as PDF bytes."""
    return _html_to_pdf(render_vulnerability_html(report, flavor, scan_id, generated))


# ── War Room report ───────────────────────────────────────────────────────────

def _build_war_matrix_chart(board: dict) -> str | None:
    """Segment x turn severity matrix — only worth building for the full
    flavor (the brief stays a 1-page summary)."""
    if not _charts_enabled():
        return None
    try:
        from . import charts
        turns = board.get("turns") or []
        scenarios = [
            {"label": f"T{t.get('turn', i) + 1}", "segment_heatmap": t.get("segment_heatmap") or []}
            for i, t in enumerate(turns)
        ]
        return charts.segment_scenario_matrix(scenarios, scenario_label="Turn")
    except Exception:
        return None


def render_war_room_html(board: dict, flavor: str, room_id: str = "", generated: str = "") -> str:
    """Render the war board as HTML for the given flavor."""
    template_name = _WAR_FLAVOR_TEMPLATES.get(flavor)
    if template_name is None:
        raise ValueError(f"Unknown war-room flavor: {flavor!r}")
    matrix_chart = _build_war_matrix_chart(board) if flavor == "full" else None
    return _env.get_template(template_name).render(
        board=board, room_id=room_id, generated=generated, styles_css=_load_styles(),
        segment_matrix_chart=matrix_chart, **_template_meta(),
    )


def render_war_room_pdf(board: dict, flavor: str, room_id: str = "", generated: str = "") -> bytes:
    """Render the war board as PDF bytes."""
    return _html_to_pdf(render_war_room_html(board, flavor, room_id, generated))


# ── Council report ────────────────────────────────────────────────────────────

def _score_level(score: float) -> str:
    """Map a 0–100 soundness score to the severity palette (high score = calm)."""
    if score >= 70:
        return "LOW"
    if score >= 50:
        return "ELEVATED"
    if score >= 30:
        return "HIGH"
    return "CRITICAL"


def _tag_judgments(report: dict) -> dict:
    """Tag the headline verdict + each judge with a severity level so templates
    stay free of threshold logic (mirrors the vulnerability renderer)."""
    report = dict(report)
    report["verdict_level"] = _VERDICT_LEVEL.get(str(report.get("consensus_verdict", "")).upper(), "ELEVATED")
    report["score_level"] = _score_level(float(report.get("soundness_score", 0)))
    report["judgments"] = [
        {**j, "level": _VERDICT_LEVEL.get(str(j.get("verdict", "")).upper(), "ELEVATED")}
        for j in (report.get("judgments") or [])
    ]
    return report


def render_council_html(report: dict, flavor: str, council_id: str = "", generated: str = "") -> str:
    """Render the council verdict report as HTML. A plenary (Full Bench) report
    gets its own template; a single-roster report uses the brief/full flavor."""
    if report.get("plenary"):
        report = dict(report)
        report["verdict_level"] = _VERDICT_LEVEL.get(str(report.get("meta_verdict", "")).upper(), "ELEVATED")
        report["score_level"] = _score_level(float(report.get("combined_soundness", 0)))
        report["reports"] = [_tag_judgments(r) for r in (report.get("reports") or [])]
        report["roster_breakdown"] = [
            {**b, "level": _VERDICT_LEVEL.get(str(b.get("consensus_verdict", "")).upper(), "ELEVATED")}
            for b in (report.get("roster_breakdown") or [])
        ]
        return _env.get_template("pdf_council_plenary.html").render(
            report=report, flavor=flavor, council_id=council_id, generated=generated,
            styles_css=_load_styles(), **_template_meta(),
        )

    template_name = _COUNCIL_FLAVOR_TEMPLATES.get(flavor)
    if template_name is None:
        raise ValueError(f"Unknown council flavor: {flavor!r}")
    return _env.get_template(template_name).render(
        report=_tag_judgments(report), council_id=council_id, generated=generated,
        styles_css=_load_styles(), **_template_meta(),
    )


def render_council_pdf(report: dict, flavor: str, council_id: str = "", generated: str = "") -> bytes:
    """Render the council verdict report as PDF bytes."""
    return _html_to_pdf(render_council_html(report, flavor, council_id, generated))
