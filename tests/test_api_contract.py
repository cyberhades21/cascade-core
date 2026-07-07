"""Contract/smoke tests: every read endpoint that doesn't require the LLM
responds with its declared shape, against the synthetic vertical."""

from __future__ import annotations


def test_dashboard(client):
    r = client.get("/api/dashboard")
    assert r.status_code == 200
    body = r.json()
    assert body["region"] == "Cascade Synthetic Fixture"   # vertical branding
    assert "recent_simulations" in body and "heatmap" in body and "system" in body


def test_agents_list(client):
    r = client.get("/api/agents/list")
    assert r.status_code == 200
    agents = r.json()["agents"]
    assert isinstance(agents, list) and len(agents) == 10
    assert {"id", "name", "type", "tier"} <= set(agents[0])


def test_agents_tier_counts(client):
    r = client.get("/api/agents/tier_counts")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == sum(body["counts"].values()) == 10
    assert set(body["counts"]) == {"1", "2", "3"}


def test_agents_seed_summary(client):
    r = client.get("/api/agents/seed-summary")
    assert r.status_code == 200
    body = r.json()
    assert body["total_agents"] == 10
    assert "faction_counts" in body and "dock_agents" in body
    # groups carry a bloc faction key in the synthetic seed
    assert body["faction_counts"].get("north") and body["faction_counts"].get("south")


def test_agents_graph(client):
    r = client.get("/api/agents")
    assert r.status_code == 200
    body = r.json()
    assert body["total_agents"] == len(body["graph"]["nodes"])
    assert body["graph"]["nodes"], "expected at least one node"


def test_agent_detail_and_404(client):
    first_id = client.get("/api/agents/list").json()["agents"][0]["id"]
    r = client.get(f"/api/agents/{first_id}")
    assert r.status_code == 200
    assert r.json()["agent"]["id"] == first_id

    assert client.get("/api/agents/NOPE-DOES-NOT-EXIST").status_code == 404


def test_sim_options_from_manifest(client):
    r = client.get("/api/config/sim-options")
    assert r.status_code == 200
    body = r.json()
    assert body["vertical"]["name"] == "synthetic"
    assert len(body["issuing_entities"]) == 2
    assert body["stimulus_templates"]
    assert set(body["agent_types"]) == {"leader", "group", "observer"}


def test_settings_get(client):
    r = client.get("/api/settings")
    assert r.status_code == 200
    body = r.json()
    assert "llm_provider" in body and "web_search_enabled" in body


def test_system_status(client):
    r = client.get("/api/system/status")
    assert r.status_code == 200
    body = r.json()
    assert {"uptime_seconds", "total_simulations", "total_agents", "status"} <= set(body)


def test_debug_llm_returns_diagnostics(client):
    # No LLM needed to pass — the handler catches connection errors and reports them.
    r = client.get("/api/debug/llm")
    assert r.status_code == 200
    assert r.json()["status"] in {"ok", "error", "unknown"}


def test_simulations_list_and_history_empty_db(client):
    r = client.get("/api/simulations")
    assert r.status_code == 200
    assert "simulations" in r.json() and "total" in r.json()

    r = client.get("/api/simulations/history?limit=10&offset=0")
    assert r.status_code == 200
    body = r.json()
    assert body["limit"] == 10 and body["offset"] == 0


def test_missing_simulation_404(client):
    assert client.get("/api/simulations/SIM-MISSING").status_code == 404
    assert client.get("/api/simulations/SIM-MISSING/results").status_code == 404
    assert client.get("/api/simulations/SIM-MISSING/status").status_code == 404


def test_spa_serves_app_routes(client):
    # Single-origin: a built SPA answers every non-API route; when the build is
    # absent we expect a clear 503 build hint instead.
    from cascade.api.app import _SPA_DIR

    spa_built = (_SPA_DIR / "index.html").is_file()
    for path in ("/", "/dashboard", "/live", "/results", "/history", "/settings"):
        r = client.get(path)
        if spa_built:
            assert r.status_code == 200
            assert "text/html" in r.headers.get("content-type", "")
        else:
            assert r.status_code == 503
