"""War Room pure board maths (cascade/analysis/war_room.py). No LLM, no engine."""

from cascade.analysis.war_room import (
    best_counters,
    board_verdict,
    build_war_board,
    momentum_trajectory,
    pick_best_move,
    score_move,
    turn_reception,
)


def _move(likelihood="HIGH", flips=2, targets="LEVY REVOLT"):
    return {
        "move": "x", "likelihood": likelihood,
        "likely_flips": [f"bloc{i}" for i in range(flips)],
        "targets_fault_line": targets,
    }


def test_score_move_weights_likelihood_and_damage():
    assert score_move(_move("HIGH", 2)) == 3.0          # 1.0 × (1+2)
    assert score_move(_move("MEDIUM", 2)) == 1.8        # 0.6 × 3
    assert score_move(_move("LOW", 0)) == 0.3           # 0.3 × 1
    # New cleavage premium
    assert score_move(_move("HIGH", 1, targets="NEW CLEAVAGE")) == 2.5  # 1.0 × 2 × 1.25


def test_pick_best_move():
    opp = {"moves": [_move("LOW", 0), _move("HIGH", 3), _move("MEDIUM", 1)]}
    assert pick_best_move(opp) == _move("HIGH", 3)
    assert pick_best_move({"moves": []}) is None


def test_best_counters_sorted_desc():
    tree = [
        {"opponent_id": "a", "opponent_name": "A", "moves": [_move("LOW", 0)]},
        {"opponent_id": "b", "opponent_name": "B", "moves": [_move("HIGH", 3)]},
        {"opponent_id": "c", "opponent_name": "C", "moves": []},
    ]
    counters = best_counters(tree)
    assert [c["opponent_id"] for c in counters] == ["b", "a"]  # c dropped (no moves)
    assert counters[0]["score"] > counters[1]["score"]


def test_turn_reception():
    assert turn_reception({"aggregate_sentiment": {
        "supportive_percent": 40, "hostile_percent": 10, "tense_percent": 10}}) == 20.0
    assert turn_reception({}) == 0.0


def test_momentum_trajectory_player_vs_opponent():
    turns = [
        {"actor_id": "me", "reception": 20.0},    # my move lands → +20
        {"actor_id": "them", "reception": 30.0},  # their move lands → -30
        {"actor_id": "them", "reception": -10.0}, # their move backfires → +10
    ]
    assert momentum_trajectory(turns, "me") == [20.0, -10.0, 0.0]


def test_board_verdict_bands():
    assert board_verdict(50)["label"] == "PLAYER COMMANDS THE BOARD"
    assert board_verdict(20)["label"] == "PLAYER ON THE FRONT FOOT"
    assert board_verdict(0)["label"] == "CONTESTED EXCHANGE"
    assert board_verdict(-20)["label"] == "OPPONENTS ON THE FRONT FOOT"
    assert board_verdict(-60)["label"] == "OPPONENTS CONTROL THE BOARD"
    assert board_verdict(-60)["level"] == "CRITICAL"


def test_build_war_board_decisive_turn():
    turns = [
        {"turn": 0, "momentum": 20.0},
        {"turn": 1, "momentum": -15.0},   # steepest drop (-35)
        {"turn": 2, "momentum": -20.0},
    ]
    board = build_war_board("me", "Me", "opening", turns, rounds_requested=3)
    assert board["rounds_played"] == 3
    assert board["final_momentum"] == -20.0
    assert board["decisive_turn"] == 1
    assert board["board_verdict"]["label"] == "OPPONENTS ON THE FRONT FOOT"
    assert board["momentum_trajectory"] == [20.0, -15.0, -20.0]
