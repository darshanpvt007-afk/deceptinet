"""Unit and integration tests for Stage 7 (CO1): PEAS, Minimax Alpha-Beta, and A* Lure Placement."""

from __future__ import annotations

import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from src.planner import (
    ATTACKER_MOVES,
    ATTACKER_TYPES,
    DECEPTINET_PEAS,
    DECEPTINET_PEAS_SPEC,
    N_ATTACKER_TYPES,
    N_PERSONAS,
    PERSONAS,
    DecoyNetworkAStar,
    DefaultPlannerAttackerModel,
    MinimaxPlanner,
    PlannerState,
    main,
    run_stage7_pipeline,
)


# ---------------------------------------------------------------------------
# 1. PEAS Specification Tests
# ---------------------------------------------------------------------------


def test_peas_specification_structure() -> None:
    for key in ("Performance", "Environment", "Actuators", "Sensors"):
        assert key in DECEPTINET_PEAS
        assert isinstance(DECEPTINET_PEAS[key], list)
        assert len(DECEPTINET_PEAS[key]) >= 2

    perf_text = " ".join(DECEPTINET_PEAS["Performance"]).lower()
    assert "engagement" in perf_text
    assert "information" in perf_text or "mitre" in perf_text
    assert "safety" in perf_text

    act_text = " ".join(DECEPTINET_PEAS["Actuators"]).lower()
    for persona_name in PERSONAS.values():
        assert persona_name in act_text

    assert DECEPTINET_PEAS_SPEC.to_dict() == DECEPTINET_PEAS


# ---------------------------------------------------------------------------
# 2. Minimax vs Alpha-Beta Equivalence & Pruning Speedup Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
@pytest.mark.parametrize("use_move_ordering", [True, False])
def test_alphabeta_matches_plain_minimax_exactly(depth: int, use_move_ordering: bool) -> None:
    planner = MinimaxPlanner(use_move_ordering=use_move_ordering, seed=42)
    test_states = [
        PlannerState(attacker_type=0, skill_bucket=0, step_bucket=0, suspicion_bucket=0, current_persona=None),
        PlannerState(attacker_type=1, skill_bucket=2, step_bucket=1, suspicion_bucket=1, current_persona=2),
        PlannerState(attacker_type=3, skill_bucket=1, step_bucket=0, suspicion_bucket=2, current_persona=1),
        PlannerState(attacker_type=4, skill_bucket=2, step_bucket=2, suspicion_bucket=3, current_persona=3),
        PlannerState(attacker_type=5, skill_bucket=0, step_bucket=1, suspicion_bucket=0, current_persona=4),
    ]
    for state in test_states:
        plain = planner.minimax_no_pruning(state, depth=depth)
        ab = planner.minimax_alphabeta(state, depth=depth)
        assert math.isclose(plain.best_value, ab.best_value, rel_tol=1e-9, abs_tol=1e-9), (
            f"Mismatch at depth={depth}, state={state}: plain={plain.best_value}, ab={ab.best_value}"
        )
        assert ab.nodes_expanded <= plain.nodes_expanded


def test_pruning_speedup_across_depths() -> None:
    planner = MinimaxPlanner(seed=42)
    records = planner.benchmark_pruning(depths=(1, 2, 3, 4))
    assert len(records) == 4

    by_depth = {r["depth"]: r for r in records}
    for d in (1, 2, 3, 4):
        assert by_depth[d]["all_values_exact_match"] is True
        assert by_depth[d]["max_abs_value_diff"] <= 1e-9

    # Depth 1 has no opponent reply so no pruning occurs
    assert by_depth[1]["node_speedup"] == pytest.approx(1.0)
    # Depths >= 2 must prune strictly fewer nodes (speedup > 1.0) and grow with depth
    for d in (2, 3, 4):
        assert by_depth[d]["node_speedup"] > 1.0
        assert by_depth[d]["alphabeta_nodes_total"] < by_depth[d]["plain_nodes_total"]
        assert by_depth[d]["pruned_branches_total"] > 0

    assert by_depth[4]["node_speedup"] > by_depth[3]["node_speedup"] > by_depth[2]["node_speedup"]


# ---------------------------------------------------------------------------
# 3. persona_values Contract & Behavioral Sanity Tests
# ---------------------------------------------------------------------------


def test_persona_values_shape_finiteness_and_exactness() -> None:
    planner = MinimaxPlanner(seed=42)

    # Check every one of the 216 abstract states at depth=2 (fast)
    for t in range(N_ATTACKER_TYPES):
        for sk in range(3):
            for st in range(3):
                for su in range(4):
                    vals = planner.persona_values(t, sk, st, su, current_persona=None, depth=2)
                    assert isinstance(vals, np.ndarray)
                    assert vals.shape == (N_PERSONAS,)
                    assert np.all(np.isfinite(vals))

    # Verify persona_values entries match plain minimax persona values exactly at depth=3
    state = PlannerState(attacker_type=3, skill_bucket=1, step_bucket=0, suspicion_bucket=1, current_persona=2)
    plain = planner.minimax_no_pruning(state, depth=3)
    pvals = planner.persona_values(3, 1, 0, 1, current_persona=2, depth=3)
    for p in range(N_PERSONAS):
        assert math.isclose(float(pvals[p]), plain.persona_values[p], rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(float(np.max(pvals)), plain.best_value, rel_tol=1e-9, abs_tol=1e-9)


def test_persona_values_cache_returns_copy_and_respects_safety_and_switching() -> None:
    planner = MinimaxPlanner(seed=42)
    v1 = planner.persona_values(5, 1, 0, 0, current_persona=None, depth=3)
    v1_orig = v1.copy()
    v1[:] = -999.0  # Mutate caller array
    v2 = planner.persona_values(5, 1, 0, 0, current_persona=None, depth=3)
    assert np.allclose(v2, v1_orig)

    # For C5_brute_forcer (5) and C2_auth_prober (2), tarpit (4) should beat disallowed high_value_lure (3)
    for unsafe_t in (2, 5):
        vals = planner.persona_values(unsafe_t, 1, 0, 0, current_persona=None, depth=3)
        assert vals[4] > vals[3]
        assert int(np.argmax(vals)) != 3

    # For C3_malware_dropper (3), high_value_lure (3) should beat minimal_banner (0)
    dropper_vals = planner.persona_values(3, 1, 0, 0, current_persona=None, depth=3)
    assert dropper_vals[3] > dropper_vals[0]

    # Staying on current persona avoids switch cost compared to switching from another persona
    stay_vals = planner.persona_values(0, 1, 1, 0, current_persona=2, depth=2)
    switch_vals = planner.persona_values(0, 1, 1, 0, current_persona=0, depth=2)
    assert stay_vals[2] > switch_vals[2]


def test_external_attacker_model_adapter_compatibility() -> None:
    class StubExternalModel:
        def move_probabilities(self, t: int, sk: int, st: int, su: int, p: int) -> dict[str, float]:
            return {m: 1.0 / len(ATTACKER_MOVES) for m in ATTACKER_MOVES}

    planner = MinimaxPlanner(attacker_model=StubExternalModel(), seed=42)
    vals = planner.persona_values(0, 0, 0, 0, current_persona=None, depth=2)
    assert vals.shape == (N_PERSONAS,)
    assert np.all(np.isfinite(vals))

    plain = planner.minimax_no_pruning((0, 0, 0, 0), depth=2)
    ab = planner.minimax_alphabeta((0, 0, 0, 0), depth=2)
    assert math.isclose(plain.best_value, ab.best_value, rel_tol=1e-9, abs_tol=1e-9)


def test_attacker_simulator_integration_when_available() -> None:
    attacker_sim = pytest.importorskip("src.attacker_sim")
    sim = attacker_sim.AttackerSimulator()
    planner = MinimaxPlanner(attacker_model=sim, seed=42)
    for t in range(N_ATTACKER_TYPES):
        state = PlannerState(t, 1, 0, 0, None)
        plain = planner.minimax_no_pruning(state, depth=3)
        ab = planner.minimax_alphabeta(state, depth=3)
        assert math.isclose(plain.best_value, ab.best_value, rel_tol=1e-9, abs_tol=1e-9)
        assert ab.nodes_expanded < plain.nodes_expanded
        vals = planner.persona_values(t, 1, 0, 0, None, depth=2)
        assert vals.shape == (N_PERSONAS,)
        assert np.all(np.isfinite(vals))


def test_alphabeta_bound_rescaling_with_nonzero_edge_rewards_depth4() -> None:
    """Regression test: non-zero edge rewards must rescale (alpha, beta) in _min_ab."""

    class AdversarialEdgeRewardModel:
        def move_probabilities(self, t: int, sk: int, st: int, su: int, p: int) -> dict[str, float]:
            return {m: 1.0 / len(ATTACKER_MOVES) for m in ATTACKER_MOVES}

        def transition_and_reward(
            self,
            state: PlannerState,
            persona: int,
            move: str,
            switch_cost: float = 0.5,
        ) -> tuple[float, PlannerState]:
            # Root step (step_bucket == 0):
            # - persona 0 yields terminal 1.0
            # - persona 1 yields step_val = +5.0 into step_bucket=1 where MIN has
            #   an inner move yielding -10.0 vs +0.5 (without bound rescaling, +0.5
            #   falsely appears <= alpha=1.0 and triggers an unsound cutoff).
            if state.step_bucket == 0:
                if persona == 0:
                    return 1.0, PlannerState(
                        state.attacker_type, state.skill_bucket, 1, state.suspicion_bucket, persona, True
                    )
                if persona == 1:
                    return 5.0, PlannerState(
                        state.attacker_type, state.skill_bucket, 1, state.suspicion_bucket, persona, False
                    )
                return -2.0, PlannerState(
                    state.attacker_type, state.skill_bucket, 1, state.suspicion_bucket, persona, True
                )
            # Inner step (step_bucket == 1):
            r = -10.0 if move == "leave" else 0.5
            return r, PlannerState(
                state.attacker_type, state.skill_bucket, 2, state.suspicion_bucket, persona, True
            )

    state = PlannerState(0, 0, 0, 0, None, False)
    for use_mo in (False, True):
        planner = MinimaxPlanner(
            attacker_model=AdversarialEdgeRewardModel(),
            gamma=0.85,
            regularization_lambda=0.0,
            use_move_ordering=use_mo,
            seed=42,
        )
        plain = planner.minimax_no_pruning(state, depth=4)
        ab = planner.minimax_alphabeta(state, depth=4)
        assert plain.best_persona == 0
        assert math.isclose(plain.best_value, 1.0, rel_tol=1e-9, abs_tol=1e-9)
        assert ab.best_persona == plain.best_persona
        assert math.isclose(ab.best_value, plain.best_value, rel_tol=1e-9, abs_tol=1e-9)

    # Also fuzz randomized non-zero edge rewards across multiple depths and orderings
    rng = np.random.default_rng(123)
    reward_table = rng.uniform(-12.0, 12.0, size=(3, N_PERSONAS, len(ATTACKER_MOVES)))
    move_idx = {m: i for i, m in enumerate(ATTACKER_MOVES)}

    class RandomEdgeModel:
        def move_probabilities(self, t: int, sk: int, st: int, su: int, p: int) -> dict[str, float]:
            return {m: 1.0 / len(ATTACKER_MOVES) for m in ATTACKER_MOVES}

        def transition_and_reward(
            self,
            state: PlannerState,
            persona: int,
            move: str,
            switch_cost: float = 0.5,
        ) -> tuple[float, PlannerState]:
            r = float(reward_table[state.step_bucket, persona, move_idx[move]])
            next_st = min(2, state.step_bucket + 1)
            term = move == "detect_decoy"
            return r, PlannerState(
                state.attacker_type, state.skill_bucket, next_st, state.suspicion_bucket, persona, term
            )

    for use_mo in (False, True):
        planner = MinimaxPlanner(
            attacker_model=RandomEdgeModel(),
            gamma=0.85,
            regularization_lambda=0.0,
            use_move_ordering=use_mo,
            seed=42,
        )
        for depth in (2, 3, 4):
            plain = planner.minimax_no_pruning(state, depth=depth)
            ab = planner.minimax_alphabeta(state, depth=depth)
            assert math.isclose(ab.best_value, plain.best_value, rel_tol=1e-9, abs_tol=1e-9)
            assert ab.nodes_expanded <= plain.nodes_expanded


def test_default_attacker_model_probabilities_valid() -> None:
    model = DefaultPlannerAttackerModel()
    for t in ATTACKER_TYPES:
        for p in PERSONAS:
            probs = model.move_probabilities(t, 1, 1, 1, p)
            assert set(probs.keys()) == set(ATTACKER_MOVES)
            assert all(0.0 < v < 1.0 for v in probs.values())
            assert math.isclose(sum(probs.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# 4. A* Decoy-Network Lure Placement Tests
# ---------------------------------------------------------------------------


def test_astar_optimal_path_and_efficiency() -> None:
    net = DecoyNetworkAStar()
    start, goal = "dmz_gateway", "high_value_lure"

    assert net.verify_heuristic_admissibility(goal) is True

    astar_res = net.astar_search(start, goal)
    dijkstra_res = net.dijkstra_search(start, goal)
    bfs_res = net.bfs_search(start, goal)
    nx_cost = float(nx.shortest_path_length(net.graph, start, goal, weight="cost"))

    # A* and Dijkstra both match exact networkx optimal weighted shortest path
    assert astar_res.path[0] == start and astar_res.path[-1] == goal
    assert math.isclose(astar_res.total_cost, nx_cost, abs_tol=1e-6)
    assert math.isclose(dijkstra_res.total_cost, nx_cost, abs_tol=1e-6)

    # A* expands strictly fewer nodes than Dijkstra and finds cheaper cost than unweighted BFS
    assert astar_res.nodes_expanded < dijkstra_res.nodes_expanded
    assert astar_res.total_cost < bfs_res.total_cost

    # Choke-point lure recommendations exclude entry & target and include optimal-path hops
    lures = net.recommend_lure_placements(start, goal, top_k=3)
    assert len(lures) == 3
    for item in lures:
        assert item["node"] not in (start, goal)
        assert item["node"] in net.graph.nodes()
        assert item["choke_point_score"] > 0.0
    assert any(item["on_optimal_path"] for item in lures)


# ---------------------------------------------------------------------------
# 5. CLI & Artifact Export Tests
# ---------------------------------------------------------------------------


def test_stage7_pipeline_and_cli_exports(tmp_path: Path) -> None:
    out_dir = tmp_path / "stage7_out"
    metrics = run_stage7_pipeline(results_dir=out_dir, seed=42)

    json_path = out_dir / "planner_metrics.json"
    speedup_png = out_dir / "pruning_speedup.png"
    astar_png = out_dir / "decoy_network_astar.png"

    assert json_path.is_file() and json_path.stat().st_size > 200
    assert speedup_png.is_file() and speedup_png.stat().st_size > 5_000
    assert astar_png.is_file() and astar_png.stat().st_size > 5_000

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["seed"] == 42
    assert "Performance" in loaded["peas"]
    assert loaded["decoy_network_astar"]["astar_matches_optimal"] is True
    assert loaded["decoy_network_astar"]["heuristic_admissible"] is True
    assert len(loaded["minimax_pruning_benchmark"]) == 4
    assert all(r["all_values_exact_match"] for r in loaded["minimax_pruning_benchmark"])
    assert all(r["node_speedup"] > 1.0 for r in loaded["minimax_pruning_benchmark"] if r["depth"] >= 2)
    assert metrics["seed"] == loaded["seed"]

    # Verify CLI entrypoint works cleanly
    cli_dir = tmp_path / "stage7_cli"
    main(["--results-dir", str(cli_dir), "--seed", "42"])
    assert (cli_dir / "planner_metrics.json").is_file()
    assert (cli_dir / "pruning_speedup.png").is_file()
    assert (cli_dir / "decoy_network_astar.png").is_file()
