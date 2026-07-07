"""Scoring for the placebo battery — pure numpy/stdlib over report-contract fields.

Reads only keys documented in ``docs/REPORT_CONTRACT.md`` (``outcome.level``,
``fault_lines``, ``key_anomalies``, ``outcome.net_sentiment``), so it needs no
vertical-specific knowledge and works unmodified for any fork.
"""

from __future__ import annotations

# outcome.level ranking, worst first — mirrors fault-line severity order.
_SEVERITY_ORDER = ["CRITICAL", "HIGH", "ELEVATED", "LOW"]


def severity_summary(sims: list[dict]) -> dict:
    """Signal metrics over a set of completed sims (the placebo battery, typically).

    Each ``sim`` is a store row shape (``{"id", "result", ...}``) with
    ``result`` present. On a truly inert battery every metric here should be
    near zero / all-LOW — anything materially above that is false-positive
    pressure from the engine's own severity judgment, independent of any
    domain ground truth.
    """
    fl_counts: list[int] = []
    anomaly_counts: list[int] = []
    net_sentiments: list[float] = []
    severity_counts: dict[str, int] = {s: 0 for s in _SEVERITY_ORDER}
    rows: list[dict] = []

    for sim in sims:
        result = sim.get("result") or {}
        n_fl = len(result.get("fault_lines") or [])
        n_an = len(result.get("key_anomalies") or [])
        outcome = result.get("outcome") or {}
        level = str(outcome.get("level") or "").upper()
        if level in severity_counts:
            severity_counts[level] += 1
        net = outcome.get("net_sentiment")

        fl_counts.append(n_fl)
        anomaly_counts.append(n_an)
        if net is not None:
            net_sentiments.append(float(net))
        rows.append({
            "sim_id": sim.get("id") or result.get("simulation_id"),
            "severity": level or None,
            "fault_lines": n_fl,
            "anomalies": n_an,
            "net_sentiment": net,
        })

    n = len(sims)
    n_critical = severity_counts.get("CRITICAL", 0)
    return {
        "n_sims": n,
        "severity_distribution": severity_counts,
        "pct_critical": round(n_critical / n, 4) if n else None,
        "mean_fault_lines": round(sum(fl_counts) / n, 2) if n else None,
        "mean_anomalies": round(sum(anomaly_counts) / n, 2) if n else None,
        "mean_abs_net_sentiment": (
            round(sum(abs(s) for s in net_sentiments) / len(net_sentiments), 4)
            if net_sentiments else None
        ),
        "per_sim": rows,
    }
