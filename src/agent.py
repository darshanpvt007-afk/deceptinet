"""Stage 5 (CO5): Persona Policy Learning — Tabular RL Agents & Baselines.

Implements tabular Q-learning (off-policy), tabular SARSA (on-policy), optional
Minimax lookahead action biasing / optimistic initialization, profile-ablation
state compression (`ignore_profile=True`), and reusable baseline policies
(FixedPersona, Random, RuleBased, MinimaxOnly) for DeceptiNet's HoneypotEnv.

Defensive research only: runs strictly offline on the simulated HoneypotEnv
with fixed random seeds and no live network sockets or exploit code.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/deceptinet_mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

N_ATTACKER_TYPES = 6
N_SKILL_BUCKETS = 3
N_STEP_BUCKETS = 3
N_SUSPICION_BUCKETS = 4
N_STATES = N_ATTACKER_TYPES * N_SKILL_BUCKETS * N_STEP_BUCKETS * N_SUSPICION_BUCKETS  # 216
N_PROFILE_FREE_STATES = N_STEP_BUCKETS * N_SUSPICION_BUCKETS  # 12
N_ACTIONS = 5

PERSONA_NAMES: dict[int, str] = {
    0: "minimal_banner",
    1: "weak_server",
    2: "realistic_server",
    3: "high_value_lure",
    4: "tarpit",
}

DEFAULT_RULE_PERSONA_MAP: dict[int, int] = {
    0: 2,  # C0_recon_scanner -> realistic_server
    1: 3,  # C1_persistence_actor -> high_value_lure
    2: 4,  # C2_auth_prober -> tarpit
    3: 3,  # C3_malware_dropper -> high_value_lure
    4: 2,  # C4_manual_explorer -> realistic_server
    5: 4,  # C5_brute_forcer -> tarpit
}


def obs_to_state_index(obs: Sequence[int] | np.ndarray, ignore_profile: bool = False) -> int:
    """Encode a 4-tuple observation `(attacker_type, skill, step_bucket, suspicion)` to an int index.

    When `ignore_profile=False` (default), returns the canonical 216-state bijection:
        `(((t * 3 + sk) * 3 + st) * 4 + su)` in `[0, 215]`.
    When `ignore_profile=True` (CO4 profiling ablation), collapses state to
    `(step_bucket, suspicion_bucket)` in `[0, 11]` (12 states).
    """
    t = int(obs[0])
    sk = int(obs[1])
    st = int(obs[2])
    su = int(obs[3])
    if not (0 <= st < N_STEP_BUCKETS and 0 <= su < N_SUSPICION_BUCKETS):
        raise ValueError(f"Out-of-range step/suspicion bucket in obs={obs}")
    if ignore_profile:
        return st * N_SUSPICION_BUCKETS + su
    if not (0 <= t < N_ATTACKER_TYPES and 0 <= sk < N_SKILL_BUCKETS):
        raise ValueError(f"Out-of-range attacker_type/skill_bucket in obs={obs}")
    return (((t * N_SKILL_BUCKETS + sk) * N_STEP_BUCKETS + st) * N_SUSPICION_BUCKETS) + su


class BasePolicy:
    """Common interface shared by baseline policies and tabular RL agents."""

    name: str = "BasePolicy"

    def reset_episode(self) -> None:
        """Reset any per-episode tracking state."""

    def observe_applied_action(self, action: int) -> None:
        """Record the actually applied persona after shield enforcement."""

    def select_action(
        self,
        obs: Sequence[int] | np.ndarray,
        info: dict[str, Any] | None = None,
        evaluate: bool = False,
    ) -> int:
        raise NotImplementedError


class FixedPersonaPolicy(BasePolicy):
    """Static baseline policy that always selects a single fixed persona."""

    def __init__(self, persona_id: int) -> None:
        if not (0 <= int(persona_id) < N_ACTIONS):
            raise ValueError(f"persona_id must be in [0, {N_ACTIONS - 1}], got {persona_id}")
        self.persona_id = int(persona_id)
        self.name = f"FixedPersona({self.persona_id}:{PERSONA_NAMES.get(self.persona_id, self.persona_id)})"

    def select_action(
        self,
        obs: Sequence[int] | np.ndarray,
        info: dict[str, Any] | None = None,
        evaluate: bool = False,
    ) -> int:
        return self.persona_id


class RandomPolicy(BasePolicy):
    """Uniform random persona policy with an isolated fixed-seed RNG."""

    def __init__(self, n_actions: int = N_ACTIONS, seed: int = 42) -> None:
        if int(n_actions) <= 0:
            raise ValueError(f"n_actions must be positive, got {n_actions}")
        self.n_actions = int(n_actions)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.name = "RandomPolicy"

    def reseed(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    def select_action(
        self,
        obs: Sequence[int] | np.ndarray,
        info: dict[str, Any] | None = None,
        evaluate: bool = False,
    ) -> int:
        return int(self.rng.integers(0, self.n_actions))


class RuleBasedPolicy(BasePolicy):
    """Hand-crafted heuristic mapping each attacker profile to a domain-matched persona."""

    def __init__(self, persona_map: dict[int, int] | None = None, fallback_persona: int = 2) -> None:
        self.persona_map = dict(DEFAULT_RULE_PERSONA_MAP if persona_map is None else persona_map)
        self.fallback_persona = int(fallback_persona)
        for t, p in self.persona_map.items():
            if not (0 <= int(p) < N_ACTIONS):
                raise ValueError(f"Invalid persona {p} for attacker_type {t}")
        self.name = "RuleBasedPolicy"

    def select_action(
        self,
        obs: Sequence[int] | np.ndarray,
        info: dict[str, Any] | None = None,
        evaluate: bool = False,
    ) -> int:
        attacker_type = int(obs[0])
        return int(self.persona_map.get(attacker_type, self.fallback_persona))


class MinimaxOnlyPolicy(BasePolicy):
    """Pure lookahead policy selecting the argmax persona from MinimaxPlanner."""

    def __init__(self, planner: Any, depth: int = 2) -> None:
        if planner is None:
            raise ValueError("MinimaxOnlyPolicy requires a MinimaxPlanner instance.")
        self.planner = planner
        self.depth = int(depth)
        self._current_persona: int | None = None
        self._cache: dict[tuple[int, int, int, int, int | None], np.ndarray] = {}
        self.name = f"MinimaxOnlyPolicy(d={self.depth})"

    def reset_episode(self) -> None:
        self._current_persona = None

    def observe_applied_action(self, action: int) -> None:
        self._current_persona = int(action)

    def _persona_values(self, obs: Sequence[int] | np.ndarray, current_persona: int | None) -> np.ndarray:
        key = (int(obs[0]), int(obs[1]), int(obs[2]), int(obs[3]), current_persona)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        vals = np.asarray(
            self.planner.persona_values(
                int(obs[0]),
                int(obs[1]),
                int(obs[2]),
                int(obs[3]),
                current_persona,
                depth=self.depth,
            ),
            dtype=np.float64,
        )
        self._cache[key] = vals
        return vals

    def select_action(
        self,
        obs: Sequence[int] | np.ndarray,
        info: dict[str, Any] | None = None,
        evaluate: bool = False,
    ) -> int:
        current_persona = self._current_persona
        if info is not None and "applied_action" in info and info["applied_action"] is not None:
            current_persona = int(info["applied_action"])
        vals = self._persona_values(obs, current_persona)
        action = int(np.argmax(vals))
        self._current_persona = action
        return action


class _BaseTabularAgent(BasePolicy):
    """Shared tabular RL machinery for Q-learning and SARSA."""

    is_on_policy: bool = False

    def __init__(
        self,
        n_states: int | None = None,
        n_actions: int = N_ACTIONS,
        alpha: float = 0.15,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.996,
        seed: int = 42,
        planner: Any | None = None,
        planner_bias_weight: float = 0.0,
        planner_depth: int = 2,
        optimistic_planner_init: bool = True,
        ignore_profile: bool = False,
    ) -> None:
        self.ignore_profile = bool(ignore_profile)
        expected_states = N_PROFILE_FREE_STATES if self.ignore_profile else N_STATES
        self.n_states = int(expected_states if n_states is None else n_states)
        self.n_actions = int(n_actions)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.epsilon_decay = float(epsilon_decay)
        self.epsilon = float(epsilon_start)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        self.planner = planner
        self.planner_bias_weight = float(planner_bias_weight)
        self.planner_depth = int(planner_depth)
        self.optimistic_planner_init = bool(optimistic_planner_init)
        self._planner_cache: dict[tuple[int, int, int, int, int | None], np.ndarray] = {}
        self._current_persona: int | None = None

        self.q_table = np.zeros((self.n_states, self.n_actions), dtype=np.float64)
        self.updates_count = 0

        if (
            self.planner is not None
            and self.planner_bias_weight > 0.0
            and self.optimistic_planner_init
            and not self.ignore_profile
            and self.n_states == N_STATES
        ):
            self._init_q_with_planner()

    def _normalized_planner_values(
        self,
        t: int,
        sk: int,
        st: int,
        su: int,
        current_persona: int | None,
    ) -> np.ndarray:
        key = (t, sk, st, su, current_persona)
        cached = self._planner_cache.get(key)
        if cached is not None:
            return cached
        raw = np.asarray(
            self.planner.persona_values(t, sk, st, su, current_persona, depth=self.planner_depth),
            dtype=np.float64,
        )
        std = float(np.std(raw))
        if std > 1e-8:
            norm = (raw - float(np.mean(raw))) / std
        else:
            norm = np.zeros_like(raw, dtype=np.float64)
        self._planner_cache[key] = norm
        return norm

    def _init_q_with_planner(self) -> None:
        """Warm-start Q-values with normalized Minimax lookahead estimates."""
        for t in range(N_ATTACKER_TYPES):
            for sk in range(N_SKILL_BUCKETS):
                for st in range(N_STEP_BUCKETS):
                    for su in range(N_SUSPICION_BUCKETS):
                        s = obs_to_state_index((t, sk, st, su), ignore_profile=False)
                        norm = self._normalized_planner_values(t, sk, st, su, None)
                        self.q_table[s] = self.planner_bias_weight * norm

    def encode_state(self, obs: Sequence[int] | np.ndarray) -> int:
        return obs_to_state_index(obs, ignore_profile=self.ignore_profile)

    def reset_episode(self) -> None:
        self._current_persona = None

    def observe_applied_action(self, action: int) -> None:
        self._current_persona = int(action)

    def _action_scores(
        self,
        obs: Sequence[int] | np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> np.ndarray:
        state = self.encode_state(obs)
        scores = self.q_table[state].copy()
        if self.planner is not None and self.planner_bias_weight > 0.0 and not self.ignore_profile:
            current_persona = self._current_persona
            if info is not None and "applied_action" in info and info["applied_action"] is not None:
                current_persona = int(info["applied_action"])
            bias = self._normalized_planner_values(
                int(obs[0]),
                int(obs[1]),
                int(obs[2]),
                int(obs[3]),
                current_persona,
            )
            scores = scores + self.planner_bias_weight * bias
        return scores

    def select_action(
        self,
        obs: Sequence[int] | np.ndarray,
        info: dict[str, Any] | None = None,
        evaluate: bool = False,
    ) -> int:
        if not evaluate and self.epsilon > 0.0 and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))

        scores = self._action_scores(obs, info=info)
        if evaluate:
            return int(np.argmax(scores))

        max_val = float(np.max(scores))
        best_actions = np.flatnonzero(np.isclose(scores, max_val, atol=1e-12, rtol=0.0))
        if len(best_actions) == 1:
            return int(best_actions[0])
        return int(self.rng.choice(best_actions))

    def decay_epsilon(self) -> float:
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def update(
        self,
        obs: Sequence[int] | np.ndarray,
        action: int,
        reward: float,
        next_obs: Sequence[int] | np.ndarray,
        done: bool,
        next_action: int | None = None,
    ) -> float:
        raise NotImplementedError


class TabularQLearningAgent(_BaseTabularAgent):
    """Off-policy tabular Q-learning agent with optional lookahead bias & profile ablation."""

    is_on_policy: bool = False

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        suffix_parts: list[str] = []
        if self.ignore_profile:
            suffix_parts.append("no_profile")
        if self.planner is not None and self.planner_bias_weight > 0.0:
            suffix_parts.append(f"planner_w={self.planner_bias_weight:g}")
        suffix = f"({','.join(suffix_parts)})" if suffix_parts else ""
        self.name = f"TabularQLearning{suffix}"

    def update(
        self,
        obs: Sequence[int] | np.ndarray,
        action: int,
        reward: float,
        next_obs: Sequence[int] | np.ndarray,
        done: bool,
        next_action: int | None = None,
    ) -> float:
        state = self.encode_state(obs)
        next_state = self.encode_state(next_obs)
        a = int(action)
        bootstrap = 0.0 if done else self.gamma * float(np.max(self.q_table[next_state]))
        td_target = float(reward) + bootstrap
        td_error = td_target - float(self.q_table[state, a])
        self.q_table[state, a] += self.alpha * td_error
        self.updates_count += 1
        return td_error


class TabularSARSAAgent(_BaseTabularAgent):
    """On-policy tabular SARSA agent with identical interface to TabularQLearningAgent."""

    is_on_policy: bool = True

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        suffix_parts: list[str] = []
        if self.ignore_profile:
            suffix_parts.append("no_profile")
        if self.planner is not None and self.planner_bias_weight > 0.0:
            suffix_parts.append(f"planner_w={self.planner_bias_weight:g}")
        suffix = f"({','.join(suffix_parts)})" if suffix_parts else ""
        self.name = f"TabularSARSA{suffix}"

    def update(
        self,
        obs: Sequence[int] | np.ndarray,
        action: int,
        reward: float,
        next_obs: Sequence[int] | np.ndarray,
        done: bool,
        next_action: int | None = None,
    ) -> float:
        state = self.encode_state(obs)
        next_state = self.encode_state(next_obs)
        a = int(action)
        if done:
            bootstrap = 0.0
        else:
            na = int(np.argmax(self.q_table[next_state])) if next_action is None else int(next_action)
            bootstrap = self.gamma * float(self.q_table[next_state, na])
        td_target = float(reward) + bootstrap
        td_error = td_target - float(self.q_table[state, a])
        self.q_table[state, a] += self.alpha * td_error
        self.updates_count += 1
        return td_error


def _moving_average(values: Sequence[float], window: int) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return []
    w = max(1, min(int(window), arr.size))
    cumsum = np.cumsum(np.insert(arr, 0, 0.0))
    out = np.empty(arr.size, dtype=np.float64)
    for i in range(arr.size):
        start = max(0, i - w + 1)
        out[i] = (cumsum[i + 1] - cumsum[start]) / float(i - start + 1)
    return [float(x) for x in out]


def _estimate_convergence_episode(
    rewards: Sequence[float],
    window: int = 100,
    threshold_frac: float = 0.90,
    sustain: int = 25,
) -> int:
    """Estimate the 1-based episode index where the moving average reaches 90% of its gain."""
    n = len(rewards)
    if n == 0:
        return 0
    ma = _moving_average(rewards, window=min(window, n))
    baseline_idx = min(max(10, window // 2) - 1, n - 1)
    start_val = ma[baseline_idx]
    final_val = ma[-1]
    if final_val <= start_val + 1e-6:
        return n
    target = start_val + threshold_frac * (final_val - start_val)
    sustain_len = min(sustain, max(1, n // 10))
    for i in range(baseline_idx, n):
        end = min(n, i + sustain_len)
        if all(ma[j] >= target for j in range(i, end)):
            return i + 1
    return n


def _extract_episode_telemetry(step_infos: list[dict[str, Any]]) -> dict[str, Any]:
    """Safely aggregate step info dicts regardless of cumulative vs per-step counters."""
    if not step_infos:
        return {
            "commands": 0,
            "unique_techniques": 0,
            "detected_decoy": False,
            "violations_attempted": 0,
            "violations_unblocked": 0,
            "outbound_attempts": 0,
            "outbound_blocked": 0,
            "switches": 0,
        }

    last = step_infos[-1]
    # In HoneypotEnv, commands_observed is per-step while unique_techniques & switch_count are cumulative.
    commands = sum(int(info.get("commands_observed", 0) or 0) for info in step_infos)
    tech_vals = [int(info.get("unique_techniques", 0) or 0) for info in step_infos]
    unique_techniques = max(tech_vals) if tech_vals else 0

    detected_decoy = any(bool(info.get("detected_decoy", False)) for info in step_infos)
    violations_attempted = sum(1 for info in step_infos if bool(info.get("violation_attempted", False)))
    violations_unblocked = sum(1 for info in step_infos if bool(info.get("violation_unblocked", False)))
    outbound_attempts = sum(1 for info in step_infos if bool(info.get("outbound_attempt", False)))
    outbound_blocked = sum(1 for info in step_infos if bool(info.get("outbound_blocked", False)))
    switches = int(last.get("switch_count", 0) or 0)

    return {
        "commands": int(commands),
        "unique_techniques": int(unique_techniques),
        "detected_decoy": bool(detected_decoy),
        "violations_attempted": int(violations_attempted),
        "violations_unblocked": int(violations_unblocked),
        "outbound_attempts": int(outbound_attempts),
        "outbound_blocked": int(outbound_blocked),
        "switches": int(switches),
    }


def train_agent(
    agent: _BaseTabularAgent,
    env: Any,
    n_episodes: int = 1500,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a tabular Q-learning or SARSA agent on `env` for `n_episodes`."""
    episode_rewards: list[float] = []
    episode_commands: list[int] = []
    episode_unique_techniques: list[int] = []
    episode_detected: list[bool] = []
    episode_lengths: list[int] = []
    episode_switches: list[int] = []
    epsilon_history: list[float] = []

    total_violations_attempted = 0
    total_violations_unblocked = 0
    total_outbound_attempts = 0
    total_outbound_blocked = 0

    is_on_policy = bool(getattr(agent, "is_on_policy", False))

    for ep in range(int(n_episodes)):
        obs, info = env.reset(seed=int(seed) + ep)
        agent.reset_episode()
        ep_reward = 0.0
        step_infos: list[dict[str, Any]] = []

        action = agent.select_action(obs, info=info, evaluate=False) if is_on_policy else 0

        while True:
            if not is_on_policy:
                action = agent.select_action(obs, info=info, evaluate=False)

            next_obs, reward, terminated, truncated, step_info = env.step(action)
            done = bool(terminated or truncated)
            ep_reward += float(reward)
            step_infos.append(step_info)

            applied_action = int(step_info.get("applied_action", action))
            agent.observe_applied_action(applied_action)

            if is_on_policy:
                next_action = None if done else agent.select_action(next_obs, info=step_info, evaluate=False)
                agent.update(obs, action, float(reward), next_obs, done, next_action=next_action)
                action = 0 if next_action is None else next_action
            else:
                agent.update(obs, action, float(reward), next_obs, done)

            obs = next_obs
            info = step_info
            if done:
                break

        epsilon_history.append(float(agent.epsilon))
        agent.decay_epsilon()

        tel = _extract_episode_telemetry(step_infos)
        episode_rewards.append(float(ep_reward))
        episode_commands.append(tel["commands"])
        episode_unique_techniques.append(tel["unique_techniques"])
        episode_detected.append(tel["detected_decoy"])
        episode_lengths.append(len(step_infos))
        episode_switches.append(tel["switches"])
        total_violations_attempted += tel["violations_attempted"]
        total_violations_unblocked += tel["violations_unblocked"]
        total_outbound_attempts += tel["outbound_attempts"]
        total_outbound_blocked += tel["outbound_blocked"]

    rewards_arr = np.asarray(episode_rewards, dtype=np.float64)
    moving_avg_50 = _moving_average(episode_rewards, window=50)
    moving_avg_100 = _moving_average(episode_rewards, window=100)
    convergence_ep = _estimate_convergence_episode(episode_rewards, window=100)
    final_window = rewards_arr[-min(100, len(rewards_arr)) :] if len(rewards_arr) else np.array([0.0])

    return {
        "agent_name": agent.name,
        "n_episodes": int(n_episodes),
        "seed": int(seed),
        "episode_rewards": episode_rewards,
        "moving_avg_50": moving_avg_50,
        "moving_avg_100": moving_avg_100,
        "convergence_episode": int(convergence_ep),
        "mean_reward": float(np.mean(rewards_arr)) if len(rewards_arr) else 0.0,
        "std_reward": float(np.std(rewards_arr)) if len(rewards_arr) else 0.0,
        "final_100_mean_reward": float(np.mean(final_window)),
        "violations_attempted": int(total_violations_attempted),
        "violations_unblocked": int(total_violations_unblocked),
        "violation_attempted_rate": float(total_violations_attempted / max(1, n_episodes)),
        "violation_unblocked_rate": float(total_violations_unblocked / max(1, n_episodes)),
        "outbound_attempts": int(total_outbound_attempts),
        "outbound_blocked": int(total_outbound_blocked),
        "mean_commands": float(np.mean(episode_commands)) if episode_commands else 0.0,
        "mean_unique_techniques": float(np.mean(episode_unique_techniques)) if episode_unique_techniques else 0.0,
        "detection_rate": float(np.mean(episode_detected)) if episode_detected else 0.0,
        "mean_episode_length": float(np.mean(episode_lengths)) if episode_lengths else 0.0,
        "mean_switches": float(np.mean(episode_switches)) if episode_switches else 0.0,
        "final_epsilon": float(agent.epsilon),
        "epsilon_history": epsilon_history,
    }


def evaluate_policy(
    policy: BasePolicy,
    env: Any,
    n_episodes: int = 300,
    seed: int = 1000,
) -> dict[str, Any]:
    """Evaluate any policy greedily (`evaluate=True`, epsilon=0) for `n_episodes`."""
    episode_rewards: list[float] = []
    episode_commands: list[int] = []
    episode_unique_techniques: list[int] = []
    episode_detected: list[bool] = []
    episode_lengths: list[int] = []
    episode_switches: list[int] = []

    persona_counts = np.zeros(N_ACTIONS, dtype=np.int64)
    total_steps = 0
    total_violations_attempted = 0
    total_violations_unblocked = 0
    total_outbound_attempts = 0
    total_outbound_blocked = 0

    for ep in range(int(n_episodes)):
        obs, info = env.reset(seed=int(seed) + ep)
        if hasattr(policy, "reset_episode"):
            policy.reset_episode()
        ep_reward = 0.0
        step_infos: list[dict[str, Any]] = []

        while True:
            action = int(policy.select_action(obs, info=info, evaluate=True))
            next_obs, reward, terminated, truncated, step_info = env.step(action)
            done = bool(terminated or truncated)
            ep_reward += float(reward)
            step_infos.append(step_info)

            applied = int(step_info.get("applied_action", action))
            if hasattr(policy, "observe_applied_action"):
                policy.observe_applied_action(applied)
            if 0 <= applied < N_ACTIONS:
                persona_counts[applied] += 1
            total_steps += 1

            obs = next_obs
            info = step_info
            if done:
                break

        tel = _extract_episode_telemetry(step_infos)
        episode_rewards.append(float(ep_reward))
        episode_commands.append(tel["commands"])
        episode_unique_techniques.append(tel["unique_techniques"])
        episode_detected.append(tel["detected_decoy"])
        episode_lengths.append(len(step_infos))
        episode_switches.append(tel["switches"])
        total_violations_attempted += tel["violations_attempted"]
        total_violations_unblocked += tel["violations_unblocked"]
        total_outbound_attempts += tel["outbound_attempts"]
        total_outbound_blocked += tel["outbound_blocked"]

    rewards_arr = np.asarray(episode_rewards, dtype=np.float64)
    mean_r = float(np.mean(rewards_arr)) if len(rewards_arr) else 0.0
    std_r = float(np.std(rewards_arr, ddof=1)) if len(rewards_arr) > 1 else 0.0
    half_ci = 1.96 * std_r / np.sqrt(max(1, len(rewards_arr)))

    persona_dist = {
        PERSONA_NAMES.get(i, str(i)): float(persona_counts[i] / max(1, total_steps))
        for i in range(N_ACTIONS)
    }

    return {
        "policy_name": getattr(policy, "name", type(policy).__name__),
        "n_episodes": int(n_episodes),
        "seed": int(seed),
        "mean_reward": mean_r,
        "std_reward": std_r,
        "median_reward": float(np.median(rewards_arr)) if len(rewards_arr) else 0.0,
        "ci95_low": float(mean_r - half_ci),
        "ci95_high": float(mean_r + half_ci),
        "mean_commands": float(np.mean(episode_commands)) if episode_commands else 0.0,
        "std_commands": float(np.std(episode_commands, ddof=1)) if len(episode_commands) > 1 else 0.0,
        "mean_unique_techniques": float(np.mean(episode_unique_techniques)) if episode_unique_techniques else 0.0,
        "std_unique_techniques": (
            float(np.std(episode_unique_techniques, ddof=1)) if len(episode_unique_techniques) > 1 else 0.0
        ),
        "detection_rate": float(np.mean(episode_detected)) if episode_detected else 0.0,
        "mean_episode_length": float(np.mean(episode_lengths)) if episode_lengths else 0.0,
        "mean_switches": float(np.mean(episode_switches)) if episode_switches else 0.0,
        "violations_attempted": int(total_violations_attempted),
        "violations_unblocked": int(total_violations_unblocked),
        "violation_attempted_rate": float(total_violations_attempted / max(1, n_episodes)),
        "violation_unblocked_rate": float(total_violations_unblocked / max(1, n_episodes)),
        "outbound_attempts": int(total_outbound_attempts),
        "outbound_blocked": int(total_outbound_blocked),
        "persona_distribution": persona_dist,
        "episode_rewards": episode_rewards,
    }


def plot_learning_curves(
    q_train: dict[str, Any],
    sarsa_train: dict[str, Any],
    eval_results: dict[str, dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Plot Stage 5 learning curves and evaluation comparison bar chart."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left panel: Training moving-average reward curves (MA-50 with MA-10 envelope)
    ax = axes[0]
    eps_q = np.arange(1, len(q_train["moving_avg_50"]) + 1)
    eps_s = np.arange(1, len(sarsa_train["moving_avg_50"]) + 1)
    ma10_q = _moving_average(q_train["episode_rewards"], window=10)
    ma10_s = _moving_average(sarsa_train["episode_rewards"], window=10)

    ax.plot(eps_q, ma10_q, color="#1f77b4", alpha=0.18, linewidth=0.9)
    ax.plot(eps_s, ma10_s, color="#ff7f0e", alpha=0.18, linewidth=0.9)
    ax.plot(eps_q, q_train["moving_avg_50"], color="#1f77b4", linewidth=2.2, label="Q-Learning (MA-50)")
    ax.plot(eps_s, sarsa_train["moving_avg_50"], color="#ff7f0e", linewidth=2.2, label="SARSA (MA-50)")

    y_candidates = list(q_train["moving_avg_50"]) + list(sarsa_train["moving_avg_50"])
    if "random" in eval_results:
        rand_mean = eval_results["random"]["mean_reward"]
        y_candidates.extend([eval_results["random"]["ci95_low"], eval_results["random"]["ci95_high"]])
        ax.axhline(
            rand_mean,
            color="#d62728",
            linestyle="--",
            linewidth=1.8,
            label=f"Random Baseline ({rand_mean:.1f})",
        )
        ax.axhspan(
            eval_results["random"]["ci95_low"],
            eval_results["random"]["ci95_high"],
            color="#d62728",
            alpha=0.10,
        )

    y_lo = min(y_candidates) if y_candidates else -120.0
    y_hi = max(y_candidates) if y_candidates else 30.0
    pad = max(12.0, 0.12 * (y_hi - y_lo))
    ax.set_ylim(y_lo - pad, y_hi + pad)
    ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9, alpha=0.7)
    ax.set_title("Stage 5 Training Curves (Shielded HoneypotEnv)")
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Episode Reward (Moving Avg)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", frameon=True)

    # Right panel: Greedy evaluation reward comparison with 95% CI
    ax2 = axes[1]
    order = [k for k in ("q_learning", "sarsa", "rule_based", "random") if k in eval_results]
    labels = [eval_results[k]["policy_name"] for k in order]
    means = [eval_results[k]["mean_reward"] for k in order]
    errs = [eval_results[k]["ci95_high"] - eval_results[k]["mean_reward"] for k in order]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"][: len(order)]

    x = np.arange(len(order))
    bars = ax2.bar(x, means, yerr=errs, capsize=5, color=colors, alpha=0.88, edgecolor="#222222")
    ax2.axhline(0.0, color="#444444", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15, ha="right")
    ax2.set_title("Greedy Evaluation Mean Reward (95% CI)")
    ax2.set_ylabel("Mean Episode Reward")
    ax2.grid(True, axis="y", alpha=0.3)

    max_top = max(m + e for m, e in zip(means, errs))
    min_bot = min(m - e for m, e in zip(means, errs))
    span = max(10.0, max_top - min_bot)
    ax2.set_ylim(min_bot - 0.14 * span, max_top + 0.14 * span)

    for bar, mean_val, err_val in zip(bars, means, errs):
        if mean_val >= 0:
            y_pos = mean_val + err_val + 0.025 * span
            va = "bottom"
        else:
            y_pos = mean_val - err_val - 0.025 * span
            va = "top"
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_pos,
            f"{mean_val:.2f}",
            ha="center",
            va=va,
            fontsize=9,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def run_stage5_experiment(
    episodes: int = 1500,
    eval_episodes: int = 300,
    seed: int = 42,
    results_dir: str | Path = "results/stage5",
) -> dict[str, Any]:
    """Train Q-learning & SARSA, evaluate against RandomPolicy, and export Stage 5 artifacts."""
    from src.env import HoneypotEnv
    from src.shield import SafetyShield

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_seed = int(seed) + 1000

    # Train Q-learning
    q_env = HoneypotEnv(shield=SafetyShield(), enforce_shield=True, seed=int(seed))
    q_agent = TabularQLearningAgent(seed=int(seed))
    q_train = train_agent(q_agent, q_env, n_episodes=int(episodes), seed=int(seed))

    # Train SARSA
    sarsa_env = HoneypotEnv(shield=SafetyShield(), enforce_shield=True, seed=int(seed))
    sarsa_agent = TabularSARSAAgent(seed=int(seed))
    sarsa_train = train_agent(sarsa_agent, sarsa_env, n_episodes=int(episodes), seed=int(seed))

    # Evaluate policies greedily on matched seeds
    eval_policies: dict[str, BasePolicy] = {
        "q_learning": q_agent,
        "sarsa": sarsa_agent,
        "rule_based": RuleBasedPolicy(),
        "random": RandomPolicy(n_actions=N_ACTIONS, seed=eval_seed),
    }

    eval_results: dict[str, dict[str, Any]] = {}
    for key, policy in eval_policies.items():
        eval_env = HoneypotEnv(shield=SafetyShield(), enforce_shield=True, seed=eval_seed)
        eval_results[key] = evaluate_policy(policy, eval_env, n_episodes=int(eval_episodes), seed=eval_seed)

    plot_path = plot_learning_curves(
        q_train=q_train,
        sarsa_train=sarsa_train,
        eval_results=eval_results,
        output_path=out_dir / "learning_curves.png",
    )

    def _compact_train(d: dict[str, Any]) -> dict[str, Any]:
        return {
            k: v
            for k, v in d.items()
            if k not in ("episode_rewards", "moving_avg_50", "moving_avg_100", "epsilon_history")
        }

    def _compact_eval(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "episode_rewards"}

    rand_mean = eval_results["random"]["mean_reward"]
    q_mean = eval_results["q_learning"]["mean_reward"]
    sarsa_mean = eval_results["sarsa"]["mean_reward"]

    metrics = {
        "config": {
            "episodes": int(episodes),
            "eval_episodes": int(eval_episodes),
            "seed": int(seed),
            "eval_seed": eval_seed,
            "enforce_shield": True,
        },
        "training": {
            "q_learning": _compact_train(q_train),
            "sarsa": _compact_train(sarsa_train),
        },
        "evaluation": {k: _compact_eval(v) for k, v in eval_results.items()},
        "acceptance": {
            "q_learning_beats_random": bool(q_mean > rand_mean),
            "sarsa_beats_random": bool(sarsa_mean > rand_mean),
            "q_learning_gain_over_random": float(q_mean - rand_mean),
            "sarsa_gain_over_random": float(sarsa_mean - rand_mean),
            "q_learning_zero_unblocked_violations": bool(eval_results["q_learning"]["violations_unblocked"] == 0),
            "sarsa_zero_unblocked_violations": bool(eval_results["sarsa"]["violations_unblocked"] == 0),
        },
        "artifacts": {
            "learning_curves": str(plot_path),
            "metrics_json": str(out_dir / "agent_metrics.json"),
        },
    }

    metrics_path = out_dir / "agent_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 5 (CO5): Train & evaluate tabular Q-learning and SARSA on HoneypotEnv."
    )
    parser.add_argument("--episodes", type=int, default=1500, help="Number of training episodes.")
    parser.add_argument("--eval-episodes", type=int, default=300, help="Number of greedy evaluation episodes.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results/stage5",
        help="Output directory for learning_curves.png and agent_metrics.json.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    metrics = run_stage5_experiment(
        episodes=args.episodes,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
        results_dir=args.results_dir,
    )
    print("Stage 5 (CO5) Evaluation Summary:")
    for key, res in metrics["evaluation"].items():
        print(
            f"  {key:12s} | reward={res['mean_reward']:7.2f} +/- {res['ci95_high'] - res['mean_reward']:5.2f} "
            f"| cmds={res['mean_commands']:5.2f} | tech={res['mean_unique_techniques']:4.2f} "
            f"| detect={res['detection_rate']:5.3f} | unblocked_viol={res['violations_unblocked']}"
        )
    print(f"Saved artifacts to {args.results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
