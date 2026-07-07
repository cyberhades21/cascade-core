"""Placebo battery scoring (cascade/validation/score.py). Pure dicts, no engine."""

from cascade.validation.score import severity_summary


def _sim(sim_id, level, n_fl=0, n_an=0, net=0.0):
    return {
        "id": sim_id,
        "result": {
            "outcome": {"level": level, "net_sentiment": net},
            "fault_lines": [{}] * n_fl,
            "key_anomalies": ["x"] * n_an,
        },
    }


def test_severity_summary_empty():
    summary = severity_summary([])
    assert summary["n_sims"] == 0
    assert summary["pct_critical"] is None
    assert summary["mean_fault_lines"] is None
    assert summary["severity_distribution"] == {"CRITICAL": 0, "HIGH": 0, "ELEVATED": 0, "LOW": 0}


def test_severity_summary_aggregates():
    sims = [
        _sim("A", "LOW", n_fl=0, n_an=0, net=0.1),
        _sim("B", "CRITICAL", n_fl=3, n_an=2, net=-0.6),
        _sim("C", "ELEVATED", n_fl=1, n_an=1, net=0.2),
    ]
    summary = severity_summary(sims)
    assert summary["n_sims"] == 3
    assert summary["severity_distribution"] == {"CRITICAL": 1, "HIGH": 0, "ELEVATED": 1, "LOW": 1}
    assert summary["pct_critical"] == round(1 / 3, 4)
    assert summary["mean_fault_lines"] == round((0 + 3 + 1) / 3, 2)
    assert summary["mean_anomalies"] == round((0 + 2 + 1) / 3, 2)
    assert summary["mean_abs_net_sentiment"] == round((0.1 + 0.6 + 0.2) / 3, 4)
    assert [r["sim_id"] for r in summary["per_sim"]] == ["A", "B", "C"]


def test_severity_summary_ignores_unrecognised_level():
    summary = severity_summary([_sim("A", "WEIRD")])
    assert summary["severity_distribution"] == {"CRITICAL": 0, "HIGH": 0, "ELEVATED": 0, "LOW": 0}
    assert summary["per_sim"][0]["severity"] == "WEIRD"


def test_severity_summary_skips_missing_result():
    summary = severity_summary([{"id": "no-result"}])
    assert summary["n_sims"] == 1
    assert summary["mean_fault_lines"] == 0.0
    assert summary["severity_distribution"]["LOW"] == 0
