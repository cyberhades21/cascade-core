"""Placebo battery runner (cascade/validation/placebo.py) against the synthetic
vertical with the mock LLM provider. Persistence is an in-memory stub —
this module has no dependency on cascade.api.db."""

import json

import pytest

from cascade.validation import placebo
from cascade.vertical.context import VerticalContext

from conftest import SYNTHETIC_VERTICAL

CTX = VerticalContext(SYNTHETIC_VERTICAL)


class _FakeStore:
    """Minimal stand-in for cascade.api.db.store's sim read/write surface."""

    def __init__(self):
        self.rows: dict[str, dict] = {}

    def persist(self, sim_id, stimulus, result, status):
        self.rows[sim_id] = {
            "id": sim_id, "stimulus": stimulus, "result": result,
            "status": status, "created_at": len(self.rows),
        }

    def get(self, sim_id):
        return self.rows.get(sim_id)

    def list_recent(self, status=None, limit=500):
        rows = list(self.rows.values())
        if status:
            rows = [r for r in rows if r["status"] == status]
        return sorted(rows, key=lambda r: r["created_at"], reverse=True)[:limit]


@pytest.fixture()
def battery_file(tmp_path):
    data = {
        "_meta": {"purpose": "test battery"},
        "stimuli": [
            {"id": "inert_1", "text": "Routine housekeeping announcement.",
             "type": "event", "issuing_entity": "Northern Council"},
            {"id": "inert_2", "text": "Standard annual maintenance notice.",
             "type": "event", "issuing_entity": "Southern Council"},
        ],
    }
    p = tmp_path / "placebo_stimuli.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_load_battery_skips_meta(battery_file):
    items = placebo.load_battery(battery_file)
    assert len(items) == 2
    assert {i["id"] for i in items} == {"inert_1", "inert_2"}


def test_run_battery_persists_every_stimulus(battery_file, monkeypatch):
    monkeypatch.setenv("CASCADE_LLM_PROVIDER", "mock")
    monkeypatch.setenv("CASCADE_MEMORY", "off")
    store = _FakeStore()

    sim_ids = placebo.run_battery(CTX, persist=store.persist, path=battery_file)

    assert len(sim_ids) == 2
    assert all(sid in store.rows for sid in sim_ids)
    assert all(store.rows[sid]["status"] == "complete" for sid in sim_ids)
    assert all(store.rows[sid]["stimulus"]["_placebo"] is True for sid in sim_ids)


def test_score_battery_reports_false_positive_signal(battery_file, monkeypatch):
    monkeypatch.setenv("CASCADE_LLM_PROVIDER", "mock")
    monkeypatch.setenv("CASCADE_MEMORY", "off")
    store = _FakeStore()
    placebo.run_battery(CTX, persist=store.persist, path=battery_file)

    summary = placebo.score_battery(list_recent=store.list_recent)
    assert summary["n_sims"] == 2
    assert "note" in summary
    assert set(summary["severity_distribution"]) == {"CRITICAL", "HIGH", "ELEVATED", "LOW"}


def test_score_battery_empty_store():
    store = _FakeStore()
    summary = placebo.score_battery(list_recent=store.list_recent)
    assert summary["n_sims"] == 0


def test_find_latest_placebo_run_splits_on_gap():
    store = _FakeStore()
    store.rows = {
        "old1": {"id": "old1", "stimulus": {"_placebo": True}, "result": {}, "status": "complete", "created_at": 0},
        "old2": {"id": "old2", "stimulus": {"_placebo": True}, "result": {}, "status": "complete", "created_at": 10},
        "new1": {"id": "new1", "stimulus": {"_placebo": True}, "result": {}, "status": "complete", "created_at": 5000},
    }
    latest = placebo.find_latest_placebo_run(store.list_recent)
    assert [r["id"] for r in latest] == ["new1"]
