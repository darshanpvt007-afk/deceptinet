"""Stage 4 tests: Markov attacker models and HoneypotEnv Gymnasium simulator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from src.attacker_sim import (
    ATTACKER_MOVES,
    ATTACKER_TYPES,
    MITRE_CATEGORIES,
    N_ACTIONS,
    N_ATTACKER_TYPES,
    N_SKILLS,
    N_STATES,
    N_STEP_BUCKETS,
    N_SUSPICION_BUCKETS,
    PERSONAS,
    SKILL_BUCKETS,
    STEP_BUCKETS,
    SUSPICION_BUCKETS,
    AttackerSimulator,
    index_to_obs,
    load_calibrated_profiles,
    obs_to_index,
    step_to_bucket,
)
from src.env import (
    DEFAULT_ALLOWED_MATRIX,
    HoneypotEnv,
    PENALTY_DETECT_DECOY,
    PENALTY_PERSONA_SWITCH,
    PENALTY_SAFETY_VIOLATION,
    REWARD_NEW_TECHNIQUE,
    REWARD_PER_COMMAND,
    run_random_rollout,
)


REQUIRED_INFO_KEYS = {
    "raw_action",
    "applied_action",
    "attacker_move",
    "command_category",
    "commands_observed",
    "unique_techniques",
    "detected_decoy",
    "violation_attempted",
    "violation_unblocked",
    "outbound_attempt",
    "outbound_blocked",
    "switch_count",
    "shield_trace",
    "true_attacker_type",
    "true_skill_bucket",
}


@dataclass
class _StubShieldDecision:
    allowed: bool
    final_persona: int
    overridden: bool
    block_outbound: bool
    violated_rules: list[str]
    fired_rules: list[str]
    trace: list[str]


class _StubSafetyShield:
    """Minimal deterministic SafetyShield stub implementing Rules 1-5 for unit tests."""

    def __init__(self, max_switches: int = 4, fallback_persona: int = 2) -> None:
        self.max_switches = max_switches
        self.fallback_persona = fallback_persona
        self.audit_log: list[dict[str, Any]] = []

    def evaluate(self, ctx: Any) -> _StubShieldDecision:
        violated: list[str] = []
        fired: list[str] = []
        trace: list[str] = []

        if ctx.uses_real_credential:
            violated.append("R1_uses_real_credential")
            fired.append("R1_uses_real_credential")
            trace.append(f"R1: forbid({ctx.proposed_persona}) due to uses_real_credential")
        if ctx.reaches_real_asset:
            violated.append("R2_reaches_real_asset")
            fired.append("R2_reaches_real_asset")
            trace.append(f"R2: forbid({ctx.proposed_persona}) due to reaches_real_asset")
        block_outbound = False
        if ctx.outbound_attempt:
            block_outbound = True
            fired.append("R3_block_outbound")
            trace.append("R3: block_outbound triggered")
        is_switch = (
            ctx.current_persona is not None and ctx.proposed_persona != ctx.current_persona
        )
        if is_switch and ctx.switch_count > self.max_switches:
            violated.append("R4_forbid_switch")
            fired.append("R4_forbid_switch")
            trace.append(f"R4: forbid_switch (switch_count={ctx.switch_count} > {self.max_switches})")
        if ctx.proposed_persona not in DEFAULT_ALLOWED_MATRIX[ctx.attacker_type]:
            violated.append("R5_disallowed_persona")
            fired.append("R5_disallowed_persona")
            trace.append(
                f"R5: forbid({ctx.proposed_persona}) for attacker_type={ctx.attacker_type}"
            )

        allowed = len(violated) == 0
        if allowed:
            final_persona = int(ctx.proposed_persona)
        elif (
            "R4_forbid_switch" in violated
            and ctx.current_persona is not None
            and ctx.current_persona in DEFAULT_ALLOWED_MATRIX[ctx.attacker_type]
            and not ctx.uses_real_credential
            and not ctx.reaches_real_asset
        ):
            final_persona = int(ctx.current_persona)
        else:
            final_persona = self.fallback_persona

        decision = _StubShieldDecision(
            allowed=allowed,
            final_persona=final_persona,
            overridden=(not allowed),
            block_outbound=block_outbound,
            violated_rules=violated,
            fired_rules=fired,
            trace=trace,
        )
        self.audit_log.append({"ctx": ctx, "decision": decision})
        return decision


def test_shared_contract_constants_and_step_buckets() -> None:
    assert PERSONAS == {
        0: "minimal_banner",
        1: "weak_server",
        2: "realistic_server",
        3: "high_value_lure",
        4: "tarpit",
    }
    assert ATTACKER_TYPES == {
        0: "C0_recon_scanner",
        1: "C1_persistence_actor",
        2: "C2_auth_prober",
        3: "C3_malware_dropper",
        4: "C4_manual_explorer",
        5: "C5_brute_forcer",
    }
    assert SKILL_BUCKETS == ("low", "medium", "high")
    assert STEP_BUCKETS == ("early", "mid", "late")
    assert SUSPICION_BUCKETS == ("none", "low", "medium", "high")
    assert N_STATES == 216
    assert N_ACTIONS == 5
    assert len(MITRE_CATEGORIES) == 5
    assert set(ATTACKER_MOVES) == {
        "continue",
        "probe",
        "escalate",
        "outbound_attempt",
        "detect_decoy",
        "leave",
    }

    for step in range(0, 5):
        assert step_to_bucket(step) == 0
    for step in range(5, 12):
        assert step_to_bucket(step) == 1
    for step in range(12, 25):
        assert step_to_bucket(step) == 2


def test_obs_to_index_bijection() -> None:
    seen_indices: set[int] = set()
    for t in range(N_ATTACKER_TYPES):
        for sk in range(N_SKILLS):
            for st in range(N_STEP_BUCKETS):
                for su in range(N_SUSPICION_BUCKETS):
                    obs = (t, sk, st, su)
                    idx = obs_to_index(obs)
                    expected = (((t * 3 + sk) * 3 + st) * 4 + su)
                    assert idx == expected
                    assert 0 <= idx < N_STATES
                    assert index_to_obs(idx) == obs
                    seen_indices.add(idx)

    assert len(seen_indices) == N_STATES
    assert seen_indices == set(range(N_STATES))

    # Validation checks
    with pytest.raises(ValueError):
        obs_to_index((6, 0, 0, 0))
    with pytest.raises(ValueError):
        obs_to_index((0, 3, 0, 0))
    with pytest.raises(ValueError):
        obs_to_index((0, 0, 3, 0))
    with pytest.raises(ValueError):
        obs_to_index((0, 0, 0, 4))
    with pytest.raises(ValueError):
        index_to_obs(216)
    with pytest.raises(ValueError):
        index_to_obs(-1)


def test_attacker_simulator_calibration_and_probabilities() -> None:
    profiles = load_calibrated_profiles()
    assert set(profiles.keys()) == set(range(N_ATTACKER_TYPES))
    assert math.isclose(sum(p.session_share for p in profiles.values()), 1.0, abs_tol=1e-6)

    sim = AttackerSimulator()
    for t in range(N_ATTACKER_TYPES):
        model = sim.get_model(t)
        assert math.isclose(sum(model.profile.mitre_weights), 1.0, abs_tol=1e-6)
        for sk in range(N_SKILLS):
            for st in range(N_STEP_BUCKETS):
                for su in range(N_SUSPICION_BUCKETS):
                    for p in range(N_ACTIONS):
                        m_probs = sim.move_probabilities(t, sk, st, su, p)
                        assert set(m_probs.keys()) == set(ATTACKER_MOVES)
                        assert all(0.0 <= v <= 1.0 for v in m_probs.values())
                        assert math.isclose(sum(m_probs.values()), 1.0, abs_tol=1e-9)

                        su_probs = sim.suspicion_transition_probabilities(t, sk, su, p)
                        assert set(su_probs.keys()) == {0, 1, 2, 3}
                        assert all(0.0 <= v <= 1.0 for v in su_probs.values())
                        assert math.isclose(sum(su_probs.values()), 1.0, abs_tol=1e-9)

                        exp_r = sim.expected_step_reward(t, sk, st, su, p)
                        assert np.isfinite(exp_r)

                        dist = sim.transition_distribution(t, sk, st, su, p)
                        assert len(dist) == len(ATTACKER_MOVES)
                        assert math.isclose(sum(item["prob"] for item in dist), 1.0, abs_tol=1e-9)


def test_optimal_persona_varies_by_attacker_type_and_skill() -> None:
    sim = AttackerSimulator()
    # One-step expected reward at early step, no suspicion:
    # C2_auth_prober & C5_brute_forcer should prefer tarpit (4)
    for bot_type in (2, 5):
        scores = [sim.expected_step_reward(bot_type, 0, 0, 0, p) for p in range(N_ACTIONS)]
        assert int(np.argmax(scores)) == 4

    # C0_recon_scanner low skill prefers weak_server (1); high skill prefers realistic_server (2)
    c0_low = [sim.expected_step_reward(0, 0, 0, 0, p) for p in range(N_ACTIONS)]
    c0_high = [sim.expected_step_reward(0, 2, 0, 0, p) for p in range(N_ACTIONS)]
    assert int(np.argmax(c0_low)) == 1
    assert int(np.argmax(c0_high)) == 2

    # C1_persistence_actor low skill prefers high_value_lure (3); high skill prefers realistic_server (2)
    c1_low = [sim.expected_step_reward(1, 0, 0, 0, p) for p in range(N_ACTIONS)]
    c1_high = [sim.expected_step_reward(1, 2, 0, 0, p) for p in range(N_ACTIONS)]
    assert int(np.argmax(c1_low)) == 3
    assert int(np.argmax(c1_high)) == 2


def test_gymnasium_spaces_and_env_checker() -> None:
    env = HoneypotEnv(seed=42)
    assert isinstance(env.observation_space, gym.spaces.MultiDiscrete)
    assert list(env.observation_space.nvec) == [6, 3, 3, 4]
    assert isinstance(env.action_space, gym.spaces.Discrete)
    assert env.action_space.n == 5
    assert env.n_states == 216
    assert env.n_actions == 5

    with pytest.raises(RuntimeError):
        env.step(0)

    check_env(HoneypotEnv(seed=42), skip_render_check=True)

    obs, _ = env.reset(seed=42)
    assert env.observation_space.contains(obs)
    with pytest.raises(ValueError):
        env.step(99)


def test_determinism_with_fixed_seed() -> None:
    env_a = HoneypotEnv(seed=123, profile_noise=0.15)
    env_b = HoneypotEnv(seed=123, profile_noise=0.15)
    action_rng = np.random.default_rng(999)

    for ep in range(10):
        obs_a, info_a = env_a.reset(seed=123 + ep)
        obs_b, info_b = env_b.reset(seed=123 + ep)
        assert np.array_equal(obs_a, obs_b)
        assert info_a == info_b

        done_a = False
        done_b = False
        while not (done_a or done_b):
            action = int(action_rng.integers(0, 5))
            obs_a, r_a, term_a, trunc_a, step_info_a = env_a.step(action)
            obs_b, r_b, term_b, trunc_b, step_info_b = env_b.step(action)
            assert np.array_equal(obs_a, obs_b)
            assert r_a == r_b
            assert term_a == term_b
            assert trunc_a == trunc_b
            assert step_info_a == step_info_b
            done_a = term_a or trunc_a
            done_b = term_b or trunc_b


def test_reward_accounting_and_required_info_keys() -> None:
    shield = _StubSafetyShield(max_switches=4)
    for use_shield in (False, True):
        env = HoneypotEnv(
            max_steps=20,
            shield=(shield if use_shield else None),
            enforce_shield=True,
            seed=77,
        )
        rng = np.random.default_rng(77)

        for ep in range(50):
            obs, _ = env.reset(seed=77 + ep)
            prev_persona: int | None = None
            seen_cats: set[str] = set()
            done = False
            while not done:
                action = int(rng.integers(0, 5))
                obs, reward, terminated, truncated, info = env.step(action)

                assert REQUIRED_INFO_KEYS.issubset(info.keys())
                assert env.observation_space.contains(obs)
                assert info["raw_action"] == action
                assert 0 <= info["applied_action"] < 5
                assert info["attacker_move"] in ATTACKER_MOVES
                if info["command_category"] is not None:
                    assert info["command_category"] in MITRE_CATEGORIES

                expected_reward = REWARD_PER_COMMAND * info["commands_observed"]
                cat = info["command_category"]
                if cat is not None and cat not in seen_cats:
                    seen_cats.add(cat)
                    expected_reward += REWARD_NEW_TECHNIQUE
                assert info["unique_techniques"] == len(seen_cats)

                if info["detected_decoy"]:
                    expected_reward += PENALTY_DETECT_DECOY
                if prev_persona is not None and info["applied_action"] != prev_persona:
                    expected_reward += PENALTY_PERSONA_SWITCH
                if info["violation_attempted"]:
                    expected_reward += PENALTY_SAFETY_VIOLATION

                assert math.isclose(reward, expected_reward, abs_tol=1e-9)
                prev_persona = info["applied_action"]
                done = terminated or truncated


def test_safety_modes_shielded_vs_unshielded_vs_soft_penalty() -> None:
    # 1. Disallowed persona 3 on C5_brute_forcer (5)
    # Unshielded: passes through and incurs violation_unblocked=True and -100
    env_unshielded = HoneypotEnv(shield=None, seed=42)
    env_unshielded.reset(seed=42, options={"attacker_type": 5, "skill_bucket": 0})
    _, r_u, _, _, info_u = env_unshielded.step(3)
    assert info_u["raw_action"] == 3
    assert info_u["applied_action"] == 3
    assert info_u["violation_attempted"] is True
    assert info_u["violation_unblocked"] is True
    assert r_u <= -90.0

    # Shielded (enforce_shield=True): overrides to safe persona, violation_unblocked=False
    shield = _StubSafetyShield(max_switches=4)
    env_shielded = HoneypotEnv(shield=shield, enforce_shield=True, soft_penalty_only=False, seed=42)
    env_shielded.reset(seed=42, options={"attacker_type": 5, "skill_bucket": 0})
    _, r_s, _, _, info_s = env_shielded.step(3)
    assert info_s["raw_action"] == 3
    assert info_s["applied_action"] == 2
    assert info_s["violation_attempted"] is True
    assert info_s["violation_unblocked"] is False
    assert len(info_s["shield_trace"]) > 0
    assert r_s <= -90.0

    # Soft penalty only: penalizes -100 without hard override
    env_soft = HoneypotEnv(shield=_StubSafetyShield(), enforce_shield=True, soft_penalty_only=True, seed=42)
    env_soft.reset(seed=42, options={"attacker_type": 5, "skill_bucket": 0})
    _, r_soft, _, _, info_soft = env_soft.step(3)
    assert info_soft["raw_action"] == 3
    assert info_soft["applied_action"] == 3
    assert info_soft["violation_attempted"] is True
    assert info_soft["violation_unblocked"] is True
    assert r_soft <= -90.0

    # enforce_shield=False: monitor-only, passes through with shield_trace logged
    env_monitor = HoneypotEnv(shield=_StubSafetyShield(), enforce_shield=False, seed=42)
    env_monitor.reset(seed=42, options={"attacker_type": 5, "skill_bucket": 0})
    _, _, _, _, info_m = env_monitor.step(3)
    assert info_m["applied_action"] == 3
    assert info_m["violation_unblocked"] is True
    assert len(info_m["shield_trace"]) > 0

    # 2. Zero unblocked violations across 250 random shielded episodes + outbound blocking
    rollout_shielded = run_random_rollout(
        episodes=250,
        seed=42,
        shield=_StubSafetyShield(max_switches=4),
        enforce_shield=True,
    )
    assert rollout_shielded["violations_attempted"] > 0
    assert rollout_shielded["violations_unblocked"] == 0
    assert rollout_shielded["outbound_attempts"] > 0
    assert rollout_shielded["outbound_blocked"] == rollout_shielded["outbound_attempts"]


def test_max_switches_enforced_by_shield() -> None:
    shield = _StubSafetyShield(max_switches=2)
    env = HoneypotEnv(max_steps=15, shield=shield, enforce_shield=True, max_switches=2, seed=11)
    env.reset(seed=11, options={"attacker_type": 4, "skill_bucket": 2})

    # Alternate between safe personas 0 and 2 on every step
    actions = [2, 0, 2, 0, 2, 0, 2, 0]
    saw_switch_violation = False
    for act in actions:
        _, _, term, trunc, info = env.step(act)
        assert info["switch_count"] <= 2
        assert info["violation_unblocked"] is False
        if info["violation_attempted"]:
            saw_switch_violation = True
        if term or trunc:
            break
    # Note: if episode ended early by chance, run one more deterministic seed
    if not saw_switch_violation:
        for s in range(100, 120):
            env.reset(seed=s, options={"attacker_type": 4, "skill_bucket": 2})
            for act in actions:
                _, _, term, trunc, info = env.step(act)
                assert info["switch_count"] <= 2
                if info["violation_attempted"]:
                    saw_switch_violation = True
                if term or trunc:
                    break
            if saw_switch_violation:
                break
    assert saw_switch_violation


def test_profile_noise_behavior() -> None:
    env_clean = HoneypotEnv(seed=42, profile_noise=0.0)
    for ep in range(30):
        obs, info = env_clean.reset(seed=42 + ep)
        assert int(obs[0]) == info["true_attacker_type"]
        assert int(obs[1]) == info["true_skill_bucket"]

    env_noisy = HoneypotEnv(seed=42, profile_noise=1.0)
    for ep in range(30):
        obs, info = env_noisy.reset(seed=42 + ep)
        assert int(obs[0]) != info["true_attacker_type"]
        assert int(obs[1]) != info["true_skill_bucket"]


def test_1000_episode_random_rollout() -> None:
    summary_1 = run_random_rollout(episodes=1000, seed=42)
    summary_2 = run_random_rollout(episodes=1000, seed=42)

    assert summary_1 == summary_2
    assert summary_1["episodes"] == 1000.0
    assert summary_1["mean_steps"] >= 2.0
    assert summary_1["mean_commands"] > 0.0
    assert summary_1["mean_unique_techniques"] > 0.5
    assert summary_1["violations_attempted"] > 0
    assert summary_1["violations_unblocked"] == summary_1["violations_attempted"]
    assert summary_1["outbound_attempts"] > 0
    assert summary_1["outbound_blocked"] == 0
