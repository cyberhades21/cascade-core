from __future__ import annotations

import sqlalchemy as sa

metadata = sa.MetaData()

simulations = sa.Table(
    "simulations",
    metadata,
    sa.Column("id", sa.String, primary_key=True),
    sa.Column(
        "parent_sim_id",
        sa.String,
        sa.ForeignKey("simulations.id", ondelete="SET NULL"),
        nullable=True,
    ),
    sa.Column("created_at", sa.Float, nullable=False),
    sa.Column("completed_at", sa.Float, nullable=True),
    sa.Column("status", sa.String, nullable=False),
    sa.Column("stimulus_json", sa.Text, nullable=False),
    sa.Column("result_json", sa.Text, nullable=True),
    sa.Column("severity", sa.String, nullable=True),
    sa.Column("issuing_entity", sa.String, nullable=True),
    sa.Column("scope", sa.String, nullable=True),
    sa.Column("depth", sa.String, nullable=True),
    sa.Column("perspective", sa.String, nullable=True),
    sa.Column("text_preview", sa.String, nullable=True),
    sa.Column("llm_provider", sa.String, nullable=True),
    sa.Column("llm_model", sa.String, nullable=True),
    sa.Column("total_calls", sa.Integer, nullable=True),
    sa.Column("total_tokens", sa.Integer, nullable=True),
)

# Aggregate analysis reports — Vulnerability Scans + War Rooms. Each is an
# orchestration over many child simulations (which persist separately in the
# `simulations` table, tagged in their stimulus); this row holds the rolled-up
# exposure report / war board so History survives a server restart.
reports = sa.Table(
    "reports",
    metadata,
    sa.Column("id", sa.String, primary_key=True),          # SCAN-xxx / WAR-xxx
    sa.Column("kind", sa.String, nullable=False),          # 'vulnerability' | 'war_room'
    sa.Column("created_at", sa.Float, nullable=False),
    sa.Column("completed_at", sa.Float, nullable=True),
    sa.Column("status", sa.String, nullable=False),        # complete | error
    sa.Column("target_id", sa.String, nullable=True),      # party_id / player_id
    sa.Column("target_name", sa.String, nullable=True),    # display name
    sa.Column("title", sa.String, nullable=True),          # short preview (opening move / attack count)
    sa.Column("headline", sa.String, nullable=True),       # verdict line (e.g. "78/100 exposure")
    sa.Column("depth", sa.String, nullable=True),
    sa.Column("request_json", sa.Text, nullable=True),     # launch params
    sa.Column("report_json", sa.Text, nullable=True),      # full exposure report / war board
)

# Durable SSE event log — populated in Phase 1c.
events = sa.Table(
    "events",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column(
        "sim_id",
        sa.String,
        sa.ForeignKey("simulations.id", ondelete="CASCADE"),
        nullable=False,
    ),
    sa.Column("seq", sa.Integer, nullable=False),
    sa.Column("event_type", sa.String, nullable=False),
    sa.Column("data_json", sa.Text, nullable=False),
    sa.Column("ts", sa.Float, nullable=False),
)

# Human-verdict ledger for accuracy-labelling workflows (fork validation harnesses).
# One row per falsifiable prediction; verdict NULL = pending review.
validation_labels = sa.Table(
    "validation_labels",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column(
        "sim_id",
        sa.String,
        sa.ForeignKey("simulations.id", ondelete="CASCADE"),
        nullable=False,
    ),
    sa.Column("kind", sa.String, nullable=False),
    sa.Column("key", sa.String, nullable=False),
    sa.Column("predicted_at", sa.Float, nullable=False),
    sa.Column("review_after", sa.Float, nullable=True),
    sa.Column("verdict", sa.String, nullable=True),  # materialized | did_not | unverifiable
    sa.Column("notes", sa.Text, nullable=True),
    sa.UniqueConstraint("sim_id", "kind", "key", name="uq_validation_labels_sim_kind_key"),
)

# User accounts — populated in Phase 1d auth work.
users = sa.Table(
    "users",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("username", sa.String, nullable=False, unique=True),
    sa.Column("hashed_password", sa.String, nullable=False),
    sa.Column("role", sa.String, nullable=False, server_default="admin"),
    sa.Column("created_at", sa.Float, nullable=False),
)
