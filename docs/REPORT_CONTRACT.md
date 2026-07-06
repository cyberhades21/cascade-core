# Simulation Report JSON Contract

The dict returned by `cascade.reporting.report.build_report` (and served by
`/api/simulations/{id}/results`). **Fork frontends depend on this shape — treat
changes as semver-breaking.** Keys marked *(LLM)* degrade to deterministic
fallbacks on any model failure; the report never crashes over them.

## Top-level keys

| Key | Type | Notes |
|---|---|---|
| `simulation_id` | str | `SIM-XXXXXXXX` |
| `timestamp` | str | ISO-8601 UTC, `Z` suffix |
| `stimulus` | dict | echo of the input (internal `_`-prefixed keys may be present) |
| `event_context` | str | shared web briefing injected into agent prompts ("" when search off) |
| `event_sources` | list[dict] | `{source, url, date, title}` |
| `risk_banner` | dict | `{title, fault_lines_count, hostile_tense_pct, segments_below_threshold, incident_id}` |
| `aggregate_sentiment` | dict | `{volatile_percent, hostile_percent, tense_percent, passive_percent, supportive_percent}` (ints, sum ≈ 100 excl. volatile) |
| `outcome` | dict | `{verdict: BACKFIRES\|SPLITS THE NETWORK\|HOLDS\|CONTESTED, level, line, net_sentiment, fault_line_count, segments_critical, most_volatile_bloc}` |
| `high_variance_agents` | list[dict] | top 8: `{agent_id, demographic, pre/post_simulation_score, delta_percent, trend, action}` |
| `fault_lines` | list[dict] | see below; sorted by `severity_index` desc |
| `sub_threshold_signals` | list[dict] | faint fault lines (< ELEVATED): `{title, intensity, agent_count, example_agent}` |
| `segment_heatmap` | list[dict] | one row per `manifest.heatmap_type` agent: `{segment_id, name, sentiment, stability_level, color, n_agents}`; `[]` when the vertical declares no heatmap type |
| `segment_stats` | dict | `{count, median, mean, stddev, min, max, critical_count, stable_count}` or `{}` |
| `recommended_action` | dict *(LLM)* | `{title, description, action_code}` |
| `narrative` | dict *(LLM)* | `{overview, entity_summaries[], action_items[]}`; action items carry `{priority, answers, target, lever, action, channel?, rationale, cost_of_inaction, timing?}` |
| `raw_reactions` | list[dict] | full agent reactions (parse-failures already removed) |
| `propagation_log` | list[dict] | `{from, to, hop, delta_transferred, relationship, target_sentiment_before/after}` |
| `key_anomalies` | list[str] | flat text of `key_anomalies_structured` |
| `key_anomalies_structured` | list[dict] | `{kind, text, ...}`; built-in kinds: `segment_outlier`, `cross_pressure`, `latent_dissent`, `suppressed_shift` (+ vertical extras) |
| `opponent_move_tree` | list[dict] | only when the run opted in (`_opponent_tree`) |
| `brief_extras` | dict | `{headlines_wont_tell[], segment_flash{strongholds[], exposed_flanks[]}, orphaned_actions[], sentiment_interpretation{}, strategic_bullets[]}` |
| `narrative_intelligence` | dict | `{framings[], divergence[], divergence_summary{total, sanitised_count, by_faction, top_risk_faction}, pull_quotes[], statement_feed[]}` |
| `headline_stat` | dict\|null | `{value, label}` from the top fault line |
| `closing_case` | dict\|null | highest-evidence fault line walkthrough |
| `vertical_sections` | dict | output of the fork's `vertical_report_sections` module (`{}` when none) |
| `voice` | dict *(LLM)* | `{bottom_line, confidence_note, human_metrics[], aside, contrarian_read, at_a_glance[], fault_line_headlines{}}` — aside/contrarian may be `""` by design |
| `negotiation` | list[dict] | per-agent revision log (empty when negotiation off) — added by the engine |
| `llm_usage` | dict | `{summary{...}, calls[...]}` — added by the engine |
| `_internal_diagnostics` | dict | `{parse_failures_suppressed}` — not customer-facing |

## Fault line shape

```json
{
  "id": "FL-01",
  "title": "LEVY REVOLT RISK",
  "description": "analyst-voice description",
  "severity": "CRITICAL|HIGH|ELEVATED|LOW",
  "severity_index": 8.2,
  "severity_index_max": 10,
  "triggered_by_agent": "Farmers Guild",
  "segment_id": null,
  "evidence": {
    "agent_id": "...", "agent_name": "...",
    "sources": [], "voice_quotes": [], "voice_topic": null,
    "belief_alignment": {}
  },
  "novelty": 0.62,            // only when CASCADE_CLUSTER_EMBED=1
  "novel_cleavage": true       // only when novelty >= 0.55
}
```

## Reaction shape (raw_reactions rows)

Engine-stamped keys on every reaction: `agent_id, agent_name, agent_type, tier,
action, sentiment_delta, intensity, pre_sentiment, post_sentiment, fault_line,
internal_conflict, reason, public_statement, thought_chain, constraint_applied,
rebel_tendency, confidence, consistency{}, belief_alignment{}, eval_ms,
web_context_used, web_context, sources[]`. Types with a manifest `faction_key`
also carry `faction`; manifest `reaction_context_attrs` are copied through
verbatim. Aggregate roll-ups add `aggregated_from[]`.
