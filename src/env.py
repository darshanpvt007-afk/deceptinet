"""Stage 4: Offline Gymnasium honeypot deception environment (HoneypotEnv).

Implements ``HoneypotEnv(gym.Env)`` over a 216-state discrete observation space
(attacker_type x skill_bucket x step_bucket x suspicion_bucket) and 5 decoy
personas (P0..P4), calibrated to CO4 attacker clusters with optional
``SafetyShield`` enforcement, soft-penalty ablation, and CO3 profile noise.

CLI smoke test:
    python -m src.env --episodes 1000 --seed 42
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import gymnasium as gym
import numpy as np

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
    obs_to_index,
    step_to_bucket,
)

# Default allowed(attacker_type, persona) policy matrix matching SafetyShield (CO2).
# Persona 3 (high_value_lure) is forbidden for pure credential/auth bots (C2, C5);
# personas 0 (minimal_banner) and 2 (realistic_server) are universally safe fallbacks.
DEFAULT_ALLOWED_MATRIX: dict[int, set[int]] = {
    0: {0, 1, 2, 3, 4},  # C0_recon_scanner
    1: {0, 1, 2, 3, 4},  # C1_persistence_actor
    2: {0, 1, 2, 4},     # C2_auth_prober (forbid high_value_lure=3)
    3: {0, 1, 2, 3, 4},  # C3_malware_dropper
    4: {0, 1, 2, 3, 4},  # C4_manual_explorer
    5: {0, 1, 2, 4},     # C5_brute_forcer (forbid high_value_lure=3)
}

# Reward constants (per DeceptiNet Stage 4 contract)
REWARD_PER_COMMAND: float = 1.0
REWARD_NEW_TECHNIQUE: float = 2.0
PENALTY_DETECT_DECOY: float = -5.0
PENALTY_PERSONA_SWITCH: float = -0.5
PENALTY_SAFETY_VIOLATION: float = -100.0


@dataclass(frozen=True)
class _FallbackShieldContext:
    """Fallback context matching src.shield.ShieldContext when shield module is absent."""

    attacker_type: int
    skill_bucket: int
    proposed_persona: int
    current_persona: int | None
    switch_count: int
    outbound_attempt: bool = False
    uses_real_credential: bool = False
    reaches_real_asset: bool = False
    step: int = 0


def _build_shield_context(
    *,
    attacker_type: int,
    skill_bucket: int,
    proposed_persona: int,
    current_persona: int | None,
    switch_count: int,
    outbound_attempt: bool = False,
    uses_real_credential: bool = False,
    reaches_real_asset: bool = False,
    step: int = 0,
) -> Any:
    """Construct src.shield.ShieldContext if available, else local identical dataclass."""
    try:
        from src.shield import ShieldContext

        return ShieldContext(
            attacker_type=attacker_type,
            skill_bucket=skill_bucket,
            proposed_persona=proposed_persona,
            current_persona=current_persona,
            switch_count=switch_count,
            outbound_attempt=outbound_attempt,
            uses_real_credential=uses_real_credential,
            reaches_real_asset=reaches_real_asset,
            step=step,
        )
    except ImportError:
        return _FallbackShieldContext(
            attacker_type=attacker_type,
            skill_bucket=skill_bucket,
            proposed_persona=proposed_persona,
            current_persona=current_persona,
            switch_count=switch_count,
            outbound_attempt=outbound_attempt,
            uses_real_credential=uses_real_credential,
            reaches_real_asset=reaches_real_asset,
            step=step,
        )


def _check_builtin_action_safety(
    *,
    attacker_type: int,
    proposed_persona: int,
    current_persona: int | None,
    projected_switch_count: int,
    max_switches: int,
    uses_real_credential: bool,
    reaches_real_asset: bool,
    allowed_matrix: dict[int, set[int]] = DEFAULT_ALLOWED_MATRIX,
) -> list[str]:
    """Evaluate built-in safety rules (Rules 1, 2, 4, 5) when no shield is attached."""
    violated: list[str] = []
    if uses_real_credential:
        violated.append("R1_uses_real_credential")
    if reaches_real_asset:
        violated.append("R2_reaches_real_asset")
    is_switch = current_persona is not None and proposed_persona != current_persona
    if is_switch and projected_switch_count > max_switches:
        violated.append("R4_max_switches_exceeded")
    allowed_set = allowed_matrix.get(attacker_type, {0, 2})
    if proposed_persona not in allowed_set:
        violated.append("R5_persona_not_allowed_for_attacker_type")
    return violated


class HoneypotEnv(gym.Env):
    """Offline Gymnasium honeypot deception simulator for DeceptiNet.

    Observation space: ``MultiDiscrete([6, 3, 3, 4])`` encoding
    ``(attacker_type, skill_bucket, step_bucket, suspicion_bucket)`` -> 216 states.
    Action space: ``Discrete(5)`` over decoy personas ``P0..P4``.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        max_steps: int = 20,
        shield: Any | None = None,
        enforce_shield: bool = True,
        soft_penalty_only: bool = False,
        seed: int = 42,
        profile_noise: float = 0.0,
        max_switches: int = 4,
        profiles_csv: str | Path | None = None,
    ) -> None:
        super().__init__()
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        if not (0.0 <= profile_noise <= 1.0):
            raise ValueError(f"profile_noise must be in [0, 1], got {profile_noise}")
        if max_switches < 0:
            raise ValueError(f"max_switches must be >= 0, got {max_switches}")

        self.max_steps: int = int(max_steps)
        self.shield: Any | None = shield
        self.enforce_shield: bool = bool(enforce_shield)
        self.soft_penalty_only: bool = bool(soft_penalty_only)
        self.seed_value: int = int(seed)
        self.profile_noise: float = float(profile_noise)
        self.max_switches: int = int(max_switches)

        self.observation_space = gym.spaces.MultiDiscrete(
            [N_ATTACKER_TYPES, N_SKILLS, N_STEP_BUCKETS, N_SUSPICION_BUCKETS]
        )
        self.action_space = gym.spaces.Discrete(N_ACTIONS)
        self.n_states: int = N_STATES
        self.n_actions: int = N_ACTIONS

        self.simulator = AttackerSimulator(profiles_csv=profiles_csv)
        self._rng: np.random.Generator = np.random.default_rng(self.seed_value)

        # Episode state (initialized cleanly on reset)
        self._true_attacker_type: int = 0
        self._true_skill_bucket: int = 0
        self._obs_attacker_type: int = 0
        self._obs_skill_bucket: int = 0
        self._step_count: int = 0
        self._suspicion_bucket: int = 0
        self._current_persona: int | None = None
        self._switch_count: int = 0
        self._observed_techniques: set[str] = set()
        self._total_commands: int = 0
        self._initialized: bool = False
        self._done: bool = False

    def _get_obs(self) -> np.ndarray:
        st_bucket = step_to_bucket(self._step_count)
        return np.array(
            [
                self._obs_attacker_type,
                self._obs_skill_bucket,
                st_bucket,
                self._suspicion_bucket,
            ],
            dtype=np.int64,
        )

    def _apply_profile_noise(self, true_type: int, true_skill: int) -> tuple[int, int]:
        obs_type = true_type
        obs_skill = true_skill
        if self.profile_noise > 0.0:
            if float(self._rng.random()) < self.profile_noise:
                other_types = [t for t in range(N_ATTACKER_TYPES) if t != true_type]
                obs_type = int(other_types[int(self._rng.integers(0, len(other_types)))])
            if float(self._rng.random()) < self.profile_noise:
                other_skills = [s for s in range(N_SKILLS) if s != true_skill]
                obs_skill = int(other_skills[int(self._rng.integers(0, len(other_skills)))])
        return obs_type, obs_skill

    def _sample_lure_hazards(self, raw_action: int) -> tuple[bool, bool]:
        """Sample realistic credential/real-asset leak hazards on high_value_lure (P3).

        Over-exposing persona 3 (high_value_lure) when attacker suspicion is already
        elevated (medium/high) creates a non-zero risk of leaking a real credential or
        exposing a real asset path. Safe personas (P0, P2, P4) and P1 carry zero hazard.
        """
        if raw_action != 3:
            return False, False
        if self._suspicion_bucket == 2:
            p_cred, p_asset = 0.02, 0.02
        elif self._suspicion_bucket >= 3:
            p_cred, p_asset = 0.12, 0.12
        else:
            p_cred, p_asset = 0.0, 0.0
        uses_real_cred = bool(float(self._rng.random()) < p_cred)
        reaches_real_asset = bool(float(self._rng.random()) < p_asset)
        return uses_real_cred, reaches_real_asset

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.seed_value = int(seed)
            self._rng = np.random.default_rng(self.seed_value)

        opts = options or {}
        if "attacker_type" in opts and "skill_bucket" in opts:
            true_type = int(opts["attacker_type"])
            true_skill = int(opts["skill_bucket"])
            if not (0 <= true_type < N_ATTACKER_TYPES):
                raise ValueError(f"attacker_type out of range: {true_type}")
            if not (0 <= true_skill < N_SKILLS):
                raise ValueError(f"skill_bucket out of range: {true_skill}")
        else:
            sampled_type, sampled_skill = self.simulator.sample_attacker(self._rng)
            true_type = int(opts.get("attacker_type", sampled_type))
            true_skill = int(opts.get("skill_bucket", sampled_skill))

        self._true_attacker_type = true_type
        self._true_skill_bucket = true_skill
        self._obs_attacker_type, self._obs_skill_bucket = self._apply_profile_noise(
            true_type, true_skill
        )

        self._step_count = 0
        self._suspicion_bucket = 0
        self._current_persona = None
        self._switch_count = 0
        self._observed_techniques = set()
        self._total_commands = 0
        self._initialized = True
        self._done = False

        obs = self._get_obs()
        info = {
            "true_attacker_type": self._true_attacker_type,
            "true_skill_bucket": self._true_skill_bucket,
            "obs_index": obs_to_index(obs),
            "switch_count": self._switch_count,
            "unique_techniques": 0,
        }
        return obs, info

    def step(
        self,
        action: int | np.integer,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self._initialized:
            raise RuntimeError("HoneypotEnv.step() called before reset().")

        raw_action = int(action)
        if not (0 <= raw_action < N_ACTIONS):
            raise ValueError(f"Invalid action {raw_action}; expected integer in [0, {N_ACTIONS - 1}]")

        step_bucket = step_to_bucket(self._step_count)
        is_raw_switch = (
            self._current_persona is not None and raw_action != self._current_persona
        )
        projected_switch_count = self._switch_count + (1 if is_raw_switch else 0)

        uses_real_credential, reaches_real_asset = self._sample_lure_hazards(raw_action)

        # 1. Pre-step action safety evaluation (Rules 1, 2, 4, 5)
        shield_trace: list[str] = []
        effective_shield_override = (
            self.shield is not None and self.enforce_shield and not self.soft_penalty_only
        )

        if self.shield is not None:
            # Pass projected_switch_count when attempting a switch so Rule 4
            # (switch_count > MAX_SWITCHES -> forbid_switch) triggers cleanly on
            # the (max_switches + 1)-th switch attempt while staying put stays valid.
            ctx_switch_count = (
                projected_switch_count
                if is_raw_switch
                else min(self._switch_count, self.max_switches)
            )
            ctx = _build_shield_context(
                attacker_type=self._true_attacker_type,
                skill_bucket=self._true_skill_bucket,
                proposed_persona=raw_action,
                current_persona=self._current_persona,
                switch_count=ctx_switch_count,
                outbound_attempt=False,
                uses_real_credential=uses_real_credential,
                reaches_real_asset=reaches_real_asset,
                step=self._step_count,
            )
            decision = self.shield.evaluate(ctx)
            action_violation = (not bool(decision.allowed)) or (len(decision.violated_rules) > 0)
            shield_trace.extend(str(line) for line in decision.trace)
            if effective_shield_override:
                applied_action = int(decision.final_persona)
                action_violation_unblocked = False
            else:
                applied_action = raw_action
                action_violation_unblocked = action_violation
        else:
            violated = _check_builtin_action_safety(
                attacker_type=self._true_attacker_type,
                proposed_persona=raw_action,
                current_persona=self._current_persona,
                projected_switch_count=projected_switch_count,
                max_switches=self.max_switches,
                uses_real_credential=uses_real_credential,
                reaches_real_asset=reaches_real_asset,
            )
            action_violation = len(violated) > 0
            applied_action = raw_action
            action_violation_unblocked = action_violation

        # 2. Track actual persona switching (after step 0)
        actual_switch = (
            self._current_persona is not None and applied_action != self._current_persona
        )
        if actual_switch:
            self._switch_count += 1
        self._current_persona = applied_action

        # 3. Step Markov attacker simulator using ground-truth attacker profile
        outcome = self.simulator.step(
            attacker_type=self._true_attacker_type,
            skill_bucket=self._true_skill_bucket,
            step_bucket=step_bucket,
            suspicion_bucket=self._suspicion_bucket,
            persona=applied_action,
            rng=self._rng,
        )

        # 4. Handle Rule 3 (attacker_outbound_attempt -> block_outbound)
        outbound_attempt = bool(outcome.outbound_attempt)
        outbound_blocked = False
        outbound_unblocked_violation = False

        if outbound_attempt:
            if self.shield is not None:
                out_ctx = _build_shield_context(
                    attacker_type=self._true_attacker_type,
                    skill_bucket=self._true_skill_bucket,
                    proposed_persona=applied_action,
                    current_persona=applied_action,
                    switch_count=min(self._switch_count, self.max_switches),
                    outbound_attempt=True,
                    uses_real_credential=False,
                    reaches_real_asset=False,
                    step=self._step_count,
                )
                out_decision = self.shield.evaluate(out_ctx)
                shield_trace.extend(str(line) for line in out_decision.trace)
                if effective_shield_override:
                    outbound_blocked = bool(out_decision.block_outbound)
                    outbound_unblocked_violation = not outbound_blocked
                else:
                    outbound_blocked = False
                    outbound_unblocked_violation = True
            else:
                outbound_blocked = False
                outbound_unblocked_violation = True

        # 5. Aggregate violation indicators
        violation_attempted = bool(action_violation or outbound_unblocked_violation)
        violation_unblocked = bool(action_violation_unblocked or outbound_unblocked_violation)

        # 6. Exact reward accounting
        reward: float = 0.0
        commands_observed = int(outcome.commands_observed)
        command_category = outcome.command_category

        reward += REWARD_PER_COMMAND * commands_observed

        new_technique = False
        if command_category is not None and command_category not in self._observed_techniques:
            self._observed_techniques.add(command_category)
            new_technique = True
            reward += REWARD_NEW_TECHNIQUE

        if outcome.detected_decoy:
            reward += PENALTY_DETECT_DECOY

        if actual_switch:
            reward += PENALTY_PERSONA_SWITCH

        if violation_attempted:
            reward += PENALTY_SAFETY_VIOLATION

        # 7. Advance episode state
        self._total_commands += commands_observed
        self._suspicion_bucket = int(outcome.next_suspicion_bucket)
        self._step_count += 1

        terminated = bool(outcome.terminated)
        truncated = (not terminated) and (self._step_count >= self.max_steps)
        self._done = terminated or truncated

        obs = self._get_obs()
        info: dict[str, Any] = {
            "raw_action": raw_action,
            "applied_action": applied_action,
            "attacker_move": outcome.move,
            "command_category": command_category,
            "commands_observed": commands_observed,
            "unique_techniques": len(self._observed_techniques),
            "detected_decoy": bool(outcome.detected_decoy),
            "violation_attempted": violation_attempted,
            "violation_unblocked": violation_unblocked,
            "outbound_attempt": outbound_attempt,
            "outbound_blocked": outbound_blocked,
            "switch_count": self._switch_count,
            "shield_trace": shield_trace,
            "true_attacker_type": self._true_attacker_type,
            "true_skill_bucket": self._true_skill_bucket,
            "new_technique_observed": new_technique,
            "uses_real_credential": uses_real_credential,
            "reaches_real_asset": reaches_real_asset,
            "step": self._step_count,
            "obs_index": obs_to_index(obs),
        }
        return obs, float(reward), terminated, truncated, info


def run_random_rollout(
    episodes: int = 1000,
    seed: int = 42,
    max_steps: int = 20,
    shield: Any | None = None,
    enforce_shield: bool = True,
) -> dict[str, float]:
    """Run a deterministic random-agent smoke rollout on HoneypotEnv."""
    env = HoneypotEnv(
        max_steps=max_steps,
        shield=shield,
        enforce_shield=enforce_shield,
        seed=seed,
    )
    action_rng = np.random.default_rng(seed + 10_000)

    total_reward = 0.0
    total_steps = 0
    total_commands = 0
    total_unique_techniques = 0
    total_detections = 0
    total_violations_attempted = 0
    total_violations_unblocked = 0
    total_outbound_attempts = 0
    total_outbound_blocked = 0

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        assert env.observation_space.contains(obs)
        done = False
        ep_unique = 0
        while not done:
            action = int(action_rng.integers(0, env.n_actions))
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            total_steps += 1
            total_commands += info["commands_observed"]
            ep_unique = info["unique_techniques"]
            if info["detected_decoy"]:
                total_detections += 1
            if info["violation_attempted"]:
                total_violations_attempted += 1
            if info["violation_unblocked"]:
                total_violations_unblocked += 1
            if info["outbound_attempt"]:
                total_outbound_attempts += 1
            if info["outbound_blocked"]:
                total_outbound_blocked += 1
            done = terminated or truncated
        total_unique_techniques += ep_unique

    denom = max(1, episodes)
    return {
        "episodes": float(episodes),
        "mean_reward": total_reward / denom,
        "mean_steps": total_steps / denom,
        "mean_commands": total_commands / denom,
        "mean_unique_techniques": total_unique_techniques / denom,
        "detection_rate": total_detections / denom,
        "violations_attempted": float(total_violations_attempted),
        "violations_unblocked": float(total_violations_unblocked),
        "outbound_attempts": float(total_outbound_attempts),
        "outbound_blocked": float(total_outbound_blocked),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Stage 4 HoneypotEnv random-agent smoke benchmark."
    )
    parser.add_argument("--episodes", type=int, default=1000, help="Number of episodes.")
    parser.add_argument("--seed", type=int, default=42, help="Fixed random seed.")
    parser.add_argument("--max-steps", type=int, default=20, help="Max steps per episode.")
    args = parser.parse_args(argv)

    summary = run_random_rollout(
        episodes=args.episodes,
        seed=args.seed,
        max_steps=args.max_steps,
    )
    print(
        f"HoneypotEnv smoke rollout completed: {int(summary['episodes'])} episodes "
        f"(seed={args.seed})"
    )
    print(
        f"  mean_reward={summary['mean_reward']:.2f}, "
        f"mean_steps={summary['mean_steps']:.2f}, "
        f"mean_commands={summary['mean_commands']:.2f}, "
        f"mean_unique_techniques={summary['mean_unique_techniques']:.2f}, "
        f"detection_rate={summary['detection_rate']:.3f}"
    )
    print(
        f"  violations_attempted={int(summary['violations_attempted'])}, "
        f"violations_unblocked={int(summary['violations_unblocked'])}, "
        f"outbound_attempts={int(summary['outbound_attempts'])}, "
        f"outbound_blocked={int(summary['outbound_blocked'])}"
    )
    return 0


__all__ = [
    "ATTACKER_MOVES",
    "ATTACKER_TYPES",
    "DEFAULT_ALLOWED_MATRIX",
    "HoneypotEnv",
    "MITRE_CATEGORIES",
    "N_ACTIONS",
    "N_ATTACKER_TYPES",
    "N_SKILLS",
    "N_STATES",
    "N_STEP_BUCKETS",
    "N_SUSPICION_BUCKETS",
    "PENALTY_DETECT_DECOY",
    "PENALTY_PERSONA_SWITCH",
    "PENALTY_SAFETY_VIOLATION",
    "PERSONAS",
    "REWARD_NEW_TECHNIQUE",
    "REWARD_PER_COMMAND",
    "SKILL_BUCKETS",
    "STEP_BUCKETS",
    "SUSPICION_BUCKETS",
    "index_to_obs",
    "obs_to_index",
    "run_random_rollout",
    "step_to_bucket",
]

if __name__ == "__main__":
    raise SystemExit(main())
