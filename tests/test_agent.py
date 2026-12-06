"""Stage 5 (CO5) tests for tabular RL agents, baseline policies, and training utilities."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.agent import (
    N_ACTIONS,
    N_PROFILE_FREE_STATES,
    N_STATES,
    FixedPersonaPolicy,
    MinimaxOnlyPolicy,
    RandomPolicy,
    RuleBasedPolicy,
    TabularQLearningAgent,
    TabularSARSAAgent,
    evaluate_policy,
    obs_to_state_index,
    run_stage5_experiment,
    train_agent,
)
from src.env import HoneypotEnv, obs_to_index
from src.planner import MinimaxPlanner
from src.shield import SafetyShield


def test_obs_to_state_index_bijection_and_ignore_profile() -> None:
    seen_full: set[int] = set()
    seen_reduced: set[int] = set()
    for t in range(6):
        for sk in range(3):
            for st in range(3):
                for su in range(4):
                    obs = np.array([t, sk, st, su], dtype=np.int64)
                    idx = obs_to_state_index(obs, ignore_profile=False)
                    assert idx == obs_to_index(obs)
                    seen_full.add(idx)

                    red = obs_to_state_index(obs, ignore_profile=True)
                    seen_reduced.add(red)
                    assert red == st * 4 + su

    assert len(seen_full) == N_STATES == 216
    assert min(seen_full) == 0 and max(seen_full) == 215
    assert len(seen_reduced) == N_PROFILE_FREE_STATES == 12
    assert min(seen_reduced) == 0 and max(seen_reduced) == 11


def test_baseline_policies() -> None:
    # FixedPersonaPolicy
    for p in range(N_ACTIONS):
        pol = FixedPersonaPolicy(p)
        assert pol.select_action([0, 1, 2, 0], evaluate=True) == p
    with pytest.raises(ValueError):
        FixedPersonaPolicy(5)

    # RandomPolicy determinism & coverage
    r1 = RandomPolicy(n_actions=N_ACTIONS, seed=7)
    r2 = RandomPolicy(n_actions=N_ACTIONS, seed=7)
    seq1 = [r1.select_action([0, 0, 0, 0]) for _ in range(100)]
    seq2 = [r2.select_action([0, 0, 0, 0]) for _ in range(100)]
    assert seq1 == seq2
    assert set(seq1) == set(range(N_ACTIONS))

    # RuleBasedPolicy
    rb = RuleBasedPolicy()
    for t in range(6):
        a = rb.select_action([t, 1, 0, 0], evaluate=True)
        assert 0 <= a < N_ACTIONS

    # MinimaxOnlyPolicy integration with MinimaxPlanner + HoneypotEnv
    planner = MinimaxPlanner()
    mm = MinimaxOnlyPolicy(planner=planner, depth=2)
    env = HoneypotEnv(shield=SafetyShield(), enforce_shield=True, seed=11)
    res = evaluate_policy(mm, env, n_episodes=20, seed=101)
    assert res["n_episodes"] == 20
    assert res["violations_unblocked"] == 0
    assert np.isfinite(res["mean_reward"])


def test_reproducibility_fixed_seeds() -> None:
    for agent_cls in (TabularQLearningAgent, TabularSARSAAgent):
        env1 = HoneypotEnv(shield=SafetyShield(), enforce_shield=True, seed=42)
        env2 = HoneypotEnv(shield=SafetyShield(), enforce_shield=True, seed=42)
        a1 = agent_cls(seed=42)
        a2 = agent_cls(seed=42)

        t1 = train_agent(a1, env1, n_episodes=150, seed=42)
        t2 = train_agent(a2, env2, n_episodes=150, seed=42)

        np.testing.assert_allclose(a1.q_table, a2.q_table, atol=1e-12)
        assert t1["episode_rewards"] == t2["episode_rewards"]

        e1 = evaluate_policy(a1, HoneypotEnv(shield=SafetyShield(), enforce_shield=True, seed=100), n_episodes=40, seed=100)
        e2 = evaluate_policy(a2, HoneypotEnv(shield=SafetyShield(), enforce_shield=True, seed=100), n_episodes=40, seed=100)
        assert e1["episode_rewards"] == e2["episode_rewards"]
        assert e1["mean_reward"] == pytest.approx(e2["mean_reward"], abs=1e-12)


def test_ignore_profile_ablation_mode() -> None:
    for agent_cls in (TabularQLearningAgent, TabularSARSAAgent):
        agent = agent_cls(ignore_profile=True, seed=42)
        assert agent.q_table.shape == (N_PROFILE_FREE_STATES, N_ACTIONS)

        env = HoneypotEnv(shield=SafetyShield(), enforce_shield=True, seed=42)
        train_res = train_agent(agent, env, n_episodes=200, seed=42)
        assert train_res["violations_unblocked"] == 0

        # Observations with same (step_bucket, suspicion_bucket) must select identical greedy action
        a_obs1 = agent.select_action([0, 0, 1, 2], evaluate=True)
        a_obs2 = agent.select_action([5, 2, 1, 2], evaluate=True)
        assert a_obs1 == a_obs2

        eval_res = evaluate_policy(agent, HoneypotEnv(shield=SafetyShield(), enforce_shield=True, seed=500), n_episodes=40, seed=500)
        assert eval_res["violations_unblocked"] == 0


def test_q_learning_and_sarsa_beat_random_baseline() -> None:
    seed = 42
    eval_seed = 1042

    q_agent = TabularQLearningAgent(seed=seed)
    q_train = train_agent(
        q_agent,
        HoneypotEnv(shield=SafetyShield(), enforce_shield=True, seed=seed),
        n_episodes=800,
        seed=seed,
    )
    sarsa_agent = TabularSARSAAgent(seed=seed)
    sarsa_train = train_agent(
        sarsa_agent,
        HoneypotEnv(shield=SafetyShield(), enforce_shield=True, seed=seed),
        n_episodes=800,
        seed=seed,
    )

    q_eval = evaluate_policy(
        q_agent,
        HoneypotEnv(shield=SafetyShield(), enforce_shield=True, seed=eval_seed),
        n_episodes=150,
        seed=eval_seed,
    )
    sarsa_eval = evaluate_policy(
        sarsa_agent,
        HoneypotEnv(shield=SafetyShield(), enforce_shield=True, seed=eval_seed),
        n_episodes=150,
        seed=eval_seed,
    )
    rand_eval = evaluate_policy(
        RandomPolicy(n_actions=N_ACTIONS, seed=eval_seed),
        HoneypotEnv(shield=SafetyShield(), enforce_shield=True, seed=eval_seed),
        n_episodes=150,
        seed=eval_seed,
    )

    assert q_train["violations_unblocked"] == 0
    assert sarsa_train["violations_unblocked"] == 0
    assert q_eval["violations_unblocked"] == 0
    assert sarsa_eval["violations_unblocked"] == 0

    # Both RL agents must clearly beat RandomPolicy in mean episode reward
    assert q_eval["mean_reward"] > rand_eval["mean_reward"] + 5.0
    assert sarsa_eval["mean_reward"] > rand_eval["mean_reward"] + 5.0


def test_planner_lookahead_biasing() -> None:
    planner = MinimaxPlanner()
    agent = TabularQLearningAgent(
        seed=42,
        planner=planner,
        planner_bias_weight=0.5,
        planner_depth=2,
        optimistic_planner_init=True,
    )
    # Optimistic initialization should populate non-zero Q values immediately
    assert np.any(agent.q_table != 0.0)

    env = HoneypotEnv(shield=SafetyShield(), enforce_shield=True, seed=42)
    train_res = train_agent(agent, env, n_episodes=300, seed=42)
    eval_res = evaluate_policy(
        agent,
        HoneypotEnv(shield=SafetyShield(), enforce_shield=True, seed=700),
        n_episodes=80,
        seed=700,
    )
    rand_res = evaluate_policy(
        RandomPolicy(n_actions=N_ACTIONS, seed=700),
        HoneypotEnv(shield=SafetyShield(), enforce_shield=True, seed=700),
        n_episodes=80,
        seed=700,
    )
    assert train_res["violations_unblocked"] == 0
    assert eval_res["violations_unblocked"] == 0
    assert eval_res["mean_reward"] > rand_res["mean_reward"]


def test_stage5_experiment_artifact_export(tmp_path: Path) -> None:
    metrics = run_stage5_experiment(episodes=250, eval_episodes=60, seed=42, results_dir=tmp_path)
    plot_path = tmp_path / "learning_curves.png"
    json_path = tmp_path / "agent_metrics.json"
    assert plot_path.exists() and plot_path.stat().st_size > 1000
    assert json_path.exists()

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["acceptance"]["q_learning_zero_unblocked_violations"] is True
    assert loaded["acceptance"]["sarsa_zero_unblocked_violations"] is True
    assert loaded["evaluation"]["q_learning"]["mean_reward"] == pytest.approx(
        metrics["evaluation"]["q_learning"]["mean_reward"]
    )
