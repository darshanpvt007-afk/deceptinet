"""Stage 7 (CO1): PEAS specification, Depth-Limited Minimax with Alpha-Beta Pruning,
and A* Decoy-Network Lure Placement for DeceptiNet.

Defensive research only: operates exclusively on an offline attacker behavior model
and a simulated enterprise decoy topology (no live networks, sockets, or exploits).
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import heapq
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/deceptinet_mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


# ---------------------------------------------------------------------------
# Shared DeceptiNet Contract Constants
# ---------------------------------------------------------------------------

PERSONAS: dict[int, str] = {
    0: "minimal_banner",
    1: "weak_server",
    2: "realistic_server",
    3: "high_value_lure",
    4: "tarpit",
}

ATTACKER_TYPES: dict[int, str] = {
    0: "C0_recon_scanner",
    1: "C1_persistence_actor",
    2: "C2_auth_prober",
    3: "C3_malware_dropper",
    4: "C4_manual_explorer",
    5: "C5_brute_forcer",
}

SKILL_BUCKETS: tuple[str, ...] = ("low", "medium", "high")
STEP_BUCKETS: tuple[str, ...] = ("early", "mid", "late")
SUSPICION_BUCKETS: tuple[str, ...] = ("none", "low", "medium", "high")

ATTACKER_MOVES: tuple[str, ...] = (
    "continue",
    "probe",
    "escalate",
    "outbound_attempt",
    "detect_decoy",
    "leave",
)

N_PERSONAS = len(PERSONAS)
N_ATTACKER_TYPES = len(ATTACKER_TYPES)

# Matches SafetyShield's default allowed(T, P) policy matrix:
# P3 (high_value_lure) is disallowed for C2_auth_prober (2) and C5_brute_forcer (5).
DEFAULT_DISALLOWED_PAIRS: frozenset[tuple[int, int]] = frozenset({(2, 3), (5, 3)})


# ---------------------------------------------------------------------------
# 1. PEAS Specification (CO1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PEASSpecification:
    """Formal PEAS (Performance, Environment, Actuators, Sensors) specification."""

    agent_name: str
    performance: tuple[str, ...]
    environment: tuple[str, ...]
    actuators: tuple[str, ...]
    sensors: tuple[str, ...]
    environment_properties: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "Performance": list(self.performance),
            "Environment": list(self.environment),
            "Actuators": list(self.actuators),
            "Sensors": list(self.sensors),
            "environment_properties": dict(self.environment_properties),
        }


DECEPTINET_PEAS_SPEC = PEASSpecification(
    agent_name="DeceptiNet Adaptive Honeypot Deception Agent",
    performance=(
        "Engagement: maximize observed attacker commands and dwell steps (+1.0 per command).",
        "Information gained: maximize unique MITRE ATT&CK techniques elicited (+2.0 per new technique).",
        "Safety: enforce zero unblocked safety-shield violations (-100.0 penalty if violated), "
        "block all attacker outbound attempts, minimize decoy detection (-5.0), and limit "
        "persona switching overhead (-0.5 per switch).",
    ),
    environment=(
        "Simulated SSH/Telnet attacker sessions calibrated to empirical Cowrie log clusters "
        "(6 CO4 attacker types C0..C5 across 3 skill buckets, 3 session stages, and 4 suspicion levels).",
        "Simulated enterprise decoy network topology (DMZ gateway, middleware/jump hosts, "
        "internal subnet, and isolated high-value lure hosts).",
    ),
    actuators=(
        "Adaptive decoy persona selection across P0..P4: "
        "0=minimal_banner, 1=weak_server, 2=realistic_server, 3=high_value_lure, 4=tarpit.",
        "Safety-shield action override and outbound connection blocking.",
        "Choke-point decoy lure placement across simulated enterprise network nodes.",
    ),
    sensors=(
        "Observed attacker command stream and inferred MITRE ATT&CK tactic categories.",
        "Inter-command timing statistics and session duration/step progression.",
        "Authentication telemetry (login attempts, failure ratio) and outbound attempt flags.",
        "Estimated attacker profile (type C0..C5, skill bucket) and inferred suspicion level.",
    ),
    environment_properties={
        "observability": "Partially observable (attacker type and suspicion inferred from telemetry)",
        "determinism": "Stochastic (Markov attacker transitions; adversarial lookahead approximation)",
        "episodicity": "Sequential (current persona affects future suspicion, switch budget, and engagement)",
        "dynamism": "Dynamic / interactive (attacker adapts to decoy realism and lures)",
        "discreteness": "Discrete state space (216 abstract states) and discrete action space (5 personas)",
        "agents": "Multi-agent adversarial (Defender MAX vs. Attacker MIN)",
    },
)

DECEPTINET_PEAS: dict[str, Any] = DECEPTINET_PEAS_SPEC.to_dict()


# ---------------------------------------------------------------------------
# 2. Calibrated Standalone Attacker Model for Lookahead Planning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlannerState:
    """Compact adversarial search state mirroring HoneypotEnv's observation space."""

    attacker_type: int
    skill_bucket: int
    step_bucket: int
    suspicion_bucket: int
    current_persona: int | None = None
    terminal: bool = False


@dataclass(frozen=True)
class AttackerProfileParams:
    """Empirical cluster parameters calibrated from Stage 3 hybrid_cluster_profiles.csv."""

    name: str
    base_cmd_rate: float  # Expected commands per active turn
    new_tech_rate: float  # Expected new MITRE technique yield per active turn (early session)
    base_outbound_prob: float
    base_detect_sensitivity: float  # How quickly suspicion causes decoy detection
    # Persona affinity multipliers for (P0, P1, P2, P3, P4):
    # Higher affinity => higher engagement/escalation and lower suspicion growth.
    persona_engagement: tuple[float, float, float, float, float]
    # Suspicion pressure delta per persona (P0..P4): higher => more likely to raise suspicion.
    persona_suspicion: tuple[float, float, float, float, float]
    # Containment/time-waste bonus (e.g. tarpit engaging brute-forcers/auth-probers safely)
    persona_containment_bonus: tuple[float, float, float, float, float]


# Calibrated to results/stage3/hybrid_cluster_profiles.csv:
# C0_recon_scanner:     ~7.5 cmds, 7.1 recon, 0 outbound -> prefers realistic/weak_server
# C1_persistence_actor: ~11.2 cmds, 5.1 persist, 4.8 cleanup, 0.48 outbound -> prefers high_value_lure / realistic
# C2_auth_prober:       ~0.004 cmds, 0.71 logins -> tarpit/realistic safe; P3 disallowed
# C3_malware_dropper:   ~8.5 cmds, 2.2 dl, 2.3 exec, 0.44 outbound -> prefers high_value_lure / realistic / weak
# C4_manual_explorer:   ~11.1 cmds, 9.2 recon, 5.8s inter-cmd, 1.74 outbound -> prefers realistic_server (scrutinizes fake lures)
# C5_brute_forcer:      ~10.2 failed logins, 0.03 cmds -> tarpit optimal; P3 disallowed
CALIBRATED_PROFILES: dict[int, AttackerProfileParams] = {
    0: AttackerProfileParams(
        name="C0_recon_scanner",
        base_cmd_rate=1.35,
        new_tech_rate=0.55,
        base_outbound_prob=0.04,
        base_detect_sensitivity=0.14,
        persona_engagement=(0.40, 1.15, 1.25, 1.05, 0.55),
        persona_suspicion=(0.30, 0.14, 0.08, 0.22, 0.25),
        persona_containment_bonus=(0.0, 0.10, 0.20, 0.05, 0.15),
    ),
    1: AttackerProfileParams(
        name="C1_persistence_actor",
        base_cmd_rate=1.65,
        new_tech_rate=0.85,
        base_outbound_prob=0.16,
        base_detect_sensitivity=0.22,
        persona_engagement=(0.30, 0.70, 1.25, 1.45, 0.45),
        persona_suspicion=(0.38, 0.32, 0.10, 0.14, 0.35),
        persona_containment_bonus=(0.0, 0.0, 0.20, 0.35, 0.05),
    ),
    2: AttackerProfileParams(
        name="C2_auth_prober",
        base_cmd_rate=0.45,
        new_tech_rate=0.25,
        base_outbound_prob=0.05,
        base_detect_sensitivity=0.12,
        persona_engagement=(0.55, 0.70, 0.85, 0.50, 1.15),
        persona_suspicion=(0.20, 0.15, 0.10, 0.28, 0.08),
        persona_containment_bonus=(0.10, 0.15, 0.30, 0.0, 0.95),
    ),
    3: AttackerProfileParams(
        name="C3_malware_dropper",
        base_cmd_rate=1.55,
        new_tech_rate=0.95,
        base_outbound_prob=0.20,
        base_detect_sensitivity=0.15,
        persona_engagement=(0.25, 1.15, 1.20, 1.50, 0.40),
        persona_suspicion=(0.35, 0.15, 0.10, 0.12, 0.32),
        persona_containment_bonus=(0.0, 0.15, 0.20, 0.40, 0.05),
    ),
    4: AttackerProfileParams(
        name="C4_manual_explorer",
        base_cmd_rate=1.60,
        new_tech_rate=0.80,
        base_outbound_prob=0.22,
        base_detect_sensitivity=0.30,
        persona_engagement=(0.25, 0.65, 1.45, 1.25, 0.35),
        persona_suspicion=(0.40, 0.38, 0.08, 0.24, 0.42),
        persona_containment_bonus=(0.0, 0.0, 0.35, 0.15, 0.0),
    ),
    5: AttackerProfileParams(
        name="C5_brute_forcer",
        base_cmd_rate=0.40,
        new_tech_rate=0.20,
        base_outbound_prob=0.06,
        base_detect_sensitivity=0.10,
        persona_engagement=(0.45, 0.60, 0.80, 0.45, 1.30),
        persona_suspicion=(0.18, 0.16, 0.10, 0.30, 0.06),
        persona_containment_bonus=(0.15, 0.15, 0.30, 0.0, 1.25),
    ),
}


class DefaultPlannerAttackerModel:
    """Calibrated standalone Markov attacker transition/reward model for MinimaxPlanner.

    Mirrors the 6 CO4 attacker clusters (C0..C5), 5 personas (P0..P4), and 6 attacker moves
    so `src/planner.py` works completely standalone and can also be swapped or wrapped with
    a simulator model from `src/attacker_sim.py`.
    """

    def __init__(
        self,
        disallowed_pairs: frozenset[tuple[int, int]] = DEFAULT_DISALLOWED_PAIRS,
        safety_risk_penalty: float = 12.0,
    ) -> None:
        self.disallowed_pairs = disallowed_pairs
        self.safety_risk_penalty = float(safety_risk_penalty)

    def is_unsafe_persona(self, attacker_type: int, persona: int) -> bool:
        return (int(attacker_type), int(persona)) in self.disallowed_pairs

    def move_probabilities(
        self,
        attacker_type: int,
        skill_bucket: int,
        step_bucket: int,
        suspicion_bucket: int,
        persona: int,
    ) -> dict[str, float]:
        """Return normalized transition probabilities over the 6 ATTACKER_MOVES."""
        profile = CALIBRATED_PROFILES[int(attacker_type)]
        eng = profile.persona_engagement[int(persona)]
        susp_press = profile.persona_suspicion[int(persona)]

        skill_mult = 1.0 + 0.25 * int(skill_bucket)  # Higher skill notices mismatches faster
        step_fatigue = 0.08 * int(step_bucket)  # Late sessions are more likely to end
        susp_level = int(suspicion_bucket) / 3.0  # 0.0 .. 1.0

        p_detect = max(
            0.01,
            min(
                0.70,
                profile.base_detect_sensitivity * skill_mult * (0.35 + 1.45 * susp_level)
                + 0.40 * susp_press * (0.5 + susp_level),
            ),
        )
        p_leave = max(
            0.02,
            min(
                0.65,
                0.08 + step_fatigue + 0.16 * max(0.0, 1.15 - eng) + 0.12 * susp_level,
            ),
        )
        p_outbound = max(
            0.01,
            min(
                0.35,
                profile.base_outbound_prob * (0.75 + 0.35 * eng) * (1.0 - 0.3 * susp_level),
            ),
        )
        p_escalate = max(
            0.02,
            min(
                0.45,
                0.16 * eng * (1.0 + 0.15 * int(skill_bucket)) * (1.0 - 0.55 * susp_level),
            ),
        )
        p_probe = max(
            0.04,
            min(
                0.40,
                0.18 * (0.85 + 0.25 * int(skill_bucket)) * (0.7 + 0.6 * susp_press + 0.4 * susp_level),
            ),
        )
        p_continue = max(
            0.04,
            0.34 * eng * (1.0 - 0.45 * susp_level),
        )

        raw = {
            "continue": p_continue,
            "probe": p_probe,
            "escalate": p_escalate,
            "outbound_attempt": p_outbound,
            "detect_decoy": p_detect,
            "leave": p_leave,
        }
        total = sum(raw.values())
        return {k: v / total for k, v in raw.items()}

    def transition_and_reward(
        self,
        state: PlannerState,
        persona: int,
        move: str,
        switch_cost: float = 0.5,
    ) -> tuple[float, PlannerState]:
        """Compute deterministic immediate reward and next PlannerState for (state, persona, move)."""
        profile = CALIBRATED_PROFILES[state.attacker_type]
        eng = profile.persona_engagement[persona]
        susp_press = profile.persona_suspicion[persona]
        contain = profile.persona_containment_bonus[persona]

        # Diminishing probability of seeing a brand-new MITRE category as session progresses
        novelty_decay = (1.0, 0.60, 0.30)[state.step_bucket]
        skill_yield = 1.0 + 0.15 * state.skill_bucket

        cmd_base = profile.base_cmd_rate * eng
        tech_base = profile.new_tech_rate * eng * novelty_decay * skill_yield

        # Switch penalty when changing personas mid-session
        sw_pen = (
            float(switch_cost)
            if (state.current_persona is not None and persona != state.current_persona)
            else 0.0
        )
        # Safety violation risk penalty (steering lookahead away from shield-disallowed personas)
        safety_pen = (
            self.safety_risk_penalty
            if self.is_unsafe_persona(state.attacker_type, persona)
            else 0.0
        )

        next_step = min(2, state.step_bucket + (1 if move in ("continue", "escalate", "probe") else 0))
        next_susp = state.suspicion_bucket
        terminal = False

        if move == "continue":
            # Normal productive engagement
            reward = 1.0 * cmd_base + 2.0 * (0.55 * tech_base) + contain
            if susp_press >= 0.28 and state.suspicion_bucket < 3:
                next_susp = min(3, state.suspicion_bucket + 1)
            elif susp_press <= 0.10 and state.suspicion_bucket > 0:
                next_susp = max(0, state.suspicion_bucket - 1)
        elif move == "escalate":
            # High-intelligence yield (new techniques, deeper commands)
            reward = 1.0 * (1.25 * cmd_base) + 2.0 * (1.15 * tech_base) + 0.8 * contain
            if susp_press >= 0.24:
                next_susp = min(3, state.suspicion_bucket + 1)
        elif move == "probe":
            # Attacker probes environment realism; modest commands, suspicion tends to rise
            reward = 1.0 * (0.75 * cmd_base) + 2.0 * (0.35 * tech_base) + 0.4 * contain
            susp_inc = 1 if (susp_press >= 0.16 or state.skill_bucket >= 1) else 0
            next_susp = min(3, state.suspicion_bucket + susp_inc)
        elif move == "outbound_attempt":
            # Blocked by SafetyShield; modest intel value, slight risk/overhead
            reward = 1.0 * (0.55 * cmd_base) + 2.0 * (0.40 * tech_base) - 0.35 + 0.3 * contain
            next_susp = min(3, state.suspicion_bucket + 1)
        elif move == "detect_decoy":
            # Attacker detects honeypot and aborts: -5.0 penalty & session terminates
            reward = -5.0
            next_susp = 3
            terminal = True
        elif move == "leave":
            # Attacker disengages cleanly without detection
            reward = 0.25 * contain
            terminal = True
        else:
            raise ValueError(f"Unknown attacker move: {move!r}")

        total_reward = float(reward - sw_pen - safety_pen)
        next_state = PlannerState(
            attacker_type=state.attacker_type,
            skill_bucket=state.skill_bucket,
            step_bucket=next_step,
            suspicion_bucket=next_susp,
            current_persona=persona,
            terminal=terminal,
        )
        return total_reward, next_state

    def expected_step_value(
        self,
        state: PlannerState,
        persona: int,
        switch_cost: float = 0.5,
    ) -> float:
        """Expected immediate reward across the Markov attacker move distribution."""
        probs = self.move_probabilities(
            state.attacker_type,
            state.skill_bucket,
            state.step_bucket,
            state.suspicion_bucket,
            persona,
        )
        exp_val = 0.0
        for move, prob in probs.items():
            r, _ = self.transition_and_reward(state, persona, move, switch_cost=switch_cost)
            exp_val += prob * r
        return float(exp_val)


class _ExternalAttackerModelAdapter:
    """Optional adapter wrapping an external attacker model from `src/attacker_sim.py`.

    Uses any compatible transition/probability methods exposed by the external model,
    falling back seamlessly to `DefaultPlannerAttackerModel` for missing hooks.
    """

    def __init__(self, external_model: Any, fallback: DefaultPlannerAttackerModel) -> None:
        self.external = external_model
        self.fallback = fallback

    def is_unsafe_persona(self, attacker_type: int, persona: int) -> bool:
        return self.fallback.is_unsafe_persona(attacker_type, persona)

    def move_probabilities(
        self,
        attacker_type: int,
        skill_bucket: int,
        step_bucket: int,
        suspicion_bucket: int,
        persona: int,
    ) -> dict[str, float]:
        for method_name in ("move_probabilities", "transition_probs", "get_move_probabilities"):
            fn = getattr(self.external, method_name, None)
            if callable(fn):
                try:
                    probs = fn(attacker_type, skill_bucket, step_bucket, suspicion_bucket, persona)
                    if isinstance(probs, dict) and set(ATTACKER_MOVES).issubset(probs.keys()):
                        total = sum(max(1e-9, float(probs[m])) for m in ATTACKER_MOVES)
                        return {m: max(1e-9, float(probs[m])) / total for m in ATTACKER_MOVES}
                except TypeError:
                    pass
        return self.fallback.move_probabilities(
            attacker_type, skill_bucket, step_bucket, suspicion_bucket, persona
        )

    def transition_and_reward(
        self,
        state: PlannerState,
        persona: int,
        move: str,
        switch_cost: float = 0.5,
    ) -> tuple[float, PlannerState]:
        fn = getattr(self.external, "transition_and_reward", None)
        if callable(fn):
            try:
                return fn(state, persona, move, switch_cost=switch_cost)
            except TypeError:
                pass

        td_fn = getattr(self.external, "transition_distribution", None)
        if callable(td_fn):
            try:
                is_switch = state.current_persona is not None and persona != state.current_persona
                seen_est = (0, 2, 4)[state.step_bucket]
                outcomes = td_fn(
                    state.attacker_type,
                    state.skill_bucket,
                    state.step_bucket,
                    state.suspicion_bucket,
                    persona,
                    seen_techniques_count=seen_est,
                    is_switch=is_switch,
                )
                for item in outcomes:
                    if item.get("move") == move:
                        safety_pen = (
                            self.fallback.safety_risk_penalty
                            if self.is_unsafe_persona(state.attacker_type, persona)
                            else 0.0
                        )
                        reward = float(item["expected_reward"]) - safety_pen
                        terminal = bool(item["terminal"])
                        su_probs = item.get("next_suspicion_probs", {})
                        if su_probs:
                            next_su = int(max(su_probs.items(), key=lambda kv: (kv[1], -kv[0]))[0])
                        else:
                            next_su = state.suspicion_bucket
                        if move == "detect_decoy":
                            next_su = 3
                        next_step = min(
                            2,
                            state.step_bucket
                            + (1 if move in ("continue", "escalate", "probe") else 0),
                        )
                        return reward, PlannerState(
                            attacker_type=state.attacker_type,
                            skill_bucket=state.skill_bucket,
                            step_bucket=next_step,
                            suspicion_bucket=next_su,
                            current_persona=persona,
                            terminal=terminal,
                        )
            except TypeError:
                pass

        return self.fallback.transition_and_reward(state, persona, move, switch_cost=switch_cost)

    def expected_step_value(
        self,
        state: PlannerState,
        persona: int,
        switch_cost: float = 0.5,
    ) -> float:
        esr_fn = getattr(self.external, "expected_step_reward", None)
        if callable(esr_fn):
            try:
                is_switch = state.current_persona is not None and persona != state.current_persona
                seen_est = (0, 2, 4)[state.step_bucket]
                safety_pen = (
                    self.fallback.safety_risk_penalty
                    if self.is_unsafe_persona(state.attacker_type, persona)
                    else 0.0
                )
                return float(
                    esr_fn(
                        state.attacker_type,
                        state.skill_bucket,
                        state.step_bucket,
                        state.suspicion_bucket,
                        persona,
                        seen_techniques_count=seen_est,
                        is_switch=is_switch,
                    )
                    - safety_pen
                )
            except TypeError:
                pass

        probs = self.move_probabilities(
            state.attacker_type,
            state.skill_bucket,
            state.step_bucket,
            state.suspicion_bucket,
            persona,
        )
        exp_val = 0.0
        for move, prob in probs.items():
            r, _ = self.transition_and_reward(state, persona, move, switch_cost=switch_cost)
            exp_val += prob * r
        return float(exp_val)


# ---------------------------------------------------------------------------
# 3. Depth-Limited Minimax with Alpha-Beta Pruning (MinimaxPlanner)
# ---------------------------------------------------------------------------


@dataclass
class SearchResult:
    """Result of a depth-limited Minimax or Alpha-Beta search."""

    best_persona: int
    best_value: float
    persona_values: dict[int, float]
    nodes_expanded: int
    pruned_branches: int
    depth: int
    algorithm: str
    elapsed_ms: float


class MinimaxPlanner:
    """Depth-limited Minimax planner with Alpha-Beta pruning over DeceptiNet personas.

    Game tree convention (ply-based depth):
    - MAX nodes: Defender chooses among 5 personas P0..P4.
    - MIN nodes: Adversarial attacker selects among 6 behavioral moves M0..M5, regularized
      by the calibrated Markov prior `-lambda * ln P(move | state, persona)` so unlikely
      decoy detections cannot be forced without genuine suspicion/mismatch.
    - Depth `d = 1`: 1 ply (MAX evaluates immediate + heuristic continuation per persona).
    - Depth `d = 2`: 2 plies (MAX -> MIN).
    - Depth `d = 3`: 3 plies (MAX -> MIN -> MAX).
    - Depth `d = 4`: 4 plies (MAX -> MIN -> MAX -> MIN).

    Both `minimax_no_pruning` and `minimax_alphabeta` evaluate the exact same game tree,
    guaranteeing identical optimal values while Alpha-Beta achieves substantial pruning
    speedups for `d >= 2`.
    """

    def __init__(
        self,
        attacker_model: Any | None = None,
        gamma: float = 0.85,
        switch_cost: float = 0.5,
        regularization_lambda: float = 2.8,
        use_move_ordering: bool = True,
        seed: int = 42,
    ) -> None:
        default_model = DefaultPlannerAttackerModel()
        if attacker_model is None:
            self.model: DefaultPlannerAttackerModel | _ExternalAttackerModelAdapter = default_model
        elif isinstance(attacker_model, DefaultPlannerAttackerModel):
            self.model = attacker_model
        else:
            self.model = _ExternalAttackerModelAdapter(attacker_model, default_model)

        self.gamma = float(gamma)
        self.switch_cost = float(switch_cost)
        self.regularization_lambda = float(regularization_lambda)
        self.use_move_ordering = bool(use_move_ordering)
        self.seed = int(seed)
        self._pv_cache: dict[tuple[int, int, int, int, int | None, int], np.ndarray] = {}

    @staticmethod
    def _coerce_state(state: PlannerState | Sequence[int]) -> PlannerState:
        if isinstance(state, PlannerState):
            return state
        if len(state) >= 4:
            return PlannerState(
                attacker_type=int(state[0]),
                skill_bucket=int(state[1]),
                step_bucket=int(state[2]),
                suspicion_bucket=int(state[3]),
                current_persona=int(state[4]) if len(state) >= 5 and state[4] is not None else None,
            )
        raise ValueError(f"Cannot coerce {state!r} to PlannerState")

    def evaluate_leaf(self, state: PlannerState) -> float:
        """Heuristic leaf evaluation: expected remaining cumulative reward estimate."""
        if state.terminal:
            return 0.0

        remaining_horizon = (2.6, 1.6, 0.75)[state.step_bucket]
        best_step = max(
            self.model.expected_step_value(state, p, switch_cost=self.switch_cost)
            for p in range(N_PERSONAS)
        )
        # Suspicion penalty captures latent detection risk carried into future turns
        suspicion_risk = 0.55 * (state.suspicion_bucket ** 1.4)
        return float(remaining_horizon * best_step - suspicion_risk)

    def _evaluate_after_persona(self, state: PlannerState, persona: int) -> float:
        """1-ply leaf evaluation right after Defender selects `persona`."""
        exp_imm = self.model.expected_step_value(state, persona, switch_cost=self.switch_cost)
        probs = self.model.move_probabilities(
            state.attacker_type,
            state.skill_bucket,
            state.step_bucket,
            state.suspicion_bucket,
            persona,
        )
        # Expected continuation value weighted by survival probability
        survival_prob = max(0.0, 1.0 - probs["detect_decoy"] - probs["leave"])
        rem_horizon = (2.2, 1.25, 0.55)[state.step_bucket]
        profile = CALIBRATED_PROFILES[state.attacker_type]
        susp_drag = 1.4 * profile.persona_suspicion[persona] * (1.0 + 0.5 * state.suspicion_bucket)
        return float(exp_imm + self.gamma * survival_prob * rem_horizon * max(-2.0, exp_imm) - susp_drag)

    def _attacker_branches(
        self, state: PlannerState, persona: int
    ) -> list[tuple[str, float, PlannerState]]:
        """Generate (move, immediate_plus_regularization, next_state) for MIN node."""
        probs = self.model.move_probabilities(
            state.attacker_type,
            state.skill_bucket,
            state.step_bucket,
            state.suspicion_bucket,
            persona,
        )
        branches: list[tuple[str, float, PlannerState]] = []
        for move in ATTACKER_MOVES:
            prob = max(1e-6, probs[move])
            imm_reward, next_state = self.model.transition_and_reward(
                state, persona, move, switch_cost=self.switch_cost
            )
            # Adversarial plausibility regularization: unlikely moves cost MIN more
            reg_cost = self.regularization_lambda * (-math.log(prob))
            branches.append((move, imm_reward + reg_cost, next_state))
        return branches

    def _ordered_personas(self, state: PlannerState) -> list[int]:
        personas = list(range(N_PERSONAS))
        if not self.use_move_ordering:
            return personas
        # Descending order by fast 1-step expected value so alpha rises quickly
        personas.sort(
            key=lambda p: (
                -self.model.expected_step_value(state, p, switch_cost=self.switch_cost),
                p,
            )
        )
        return personas

    def _ordered_attacker_branches(
        self, state: PlannerState, persona: int
    ) -> list[tuple[str, float, PlannerState]]:
        branches = self._attacker_branches(state, persona)
        if not self.use_move_ordering:
            return branches
        # Ascending order by immediate adversarial value so MIN triggers alpha cutoffs early
        branches.sort(key=lambda item: (item[1] + (0.0 if item[2].terminal else 1.0), item[0]))
        return branches

    # --- Plain Minimax (No Pruning) ---

    def _max_plain(self, state: PlannerState, depth: int, counter: list[int]) -> float:
        counter[0] += 1
        if depth <= 0 or state.terminal:
            return self.evaluate_leaf(state)

        best_val = -math.inf
        for p in range(N_PERSONAS):
            if depth == 1:
                counter[0] += 1
                val = self._evaluate_after_persona(state, p)
            else:
                val = self._min_plain(state, p, depth - 1, counter)
            if val > best_val:
                best_val = val
        return best_val

    def _min_plain(
        self, state: PlannerState, persona: int, depth: int, counter: list[int]
    ) -> float:
        counter[0] += 1
        best_val = math.inf
        for _, step_val, next_state in self._attacker_branches(state, persona):
            if depth <= 1 or next_state.terminal:
                counter[0] += 1
                future = 0.0 if next_state.terminal else self.evaluate_leaf(next_state)
            else:
                future = self._max_plain(next_state, depth - 1, counter)
            val = step_val + self.gamma * future
            if val < best_val:
                best_val = val
        return best_val

    def minimax_no_pruning(
        self, state: PlannerState | Sequence[int], depth: int = 3
    ) -> SearchResult:
        """Run exact depth-limited Minimax WITHOUT alpha-beta pruning."""
        st = self._coerce_state(state)
        t0 = time.perf_counter()
        counter = [1]  # Root node
        values: dict[int, float] = {}

        if depth <= 0 or st.terminal:
            leaf_val = self.evaluate_leaf(st)
            for p in range(N_PERSONAS):
                values[p] = leaf_val
            elapsed = (time.perf_counter() - t0) * 1000.0
            return SearchResult(
                best_persona=0,
                best_value=leaf_val,
                persona_values=values,
                nodes_expanded=counter[0],
                pruned_branches=0,
                depth=depth,
                algorithm="minimax_no_pruning",
                elapsed_ms=elapsed,
            )

        best_persona = 0
        best_val = -math.inf
        for p in range(N_PERSONAS):
            if depth == 1:
                counter[0] += 1
                val = self._evaluate_after_persona(st, p)
            else:
                val = self._min_plain(st, p, depth - 1, counter)
            values[p] = float(val)
            if val > best_val:
                best_val = val
                best_persona = p

        elapsed = (time.perf_counter() - t0) * 1000.0
        return SearchResult(
            best_persona=best_persona,
            best_value=float(best_val),
            persona_values=values,
            nodes_expanded=counter[0],
            pruned_branches=0,
            depth=depth,
            algorithm="minimax_no_pruning",
            elapsed_ms=elapsed,
        )

    # --- Alpha-Beta Minimax ---

    def _max_ab(
        self,
        state: PlannerState,
        depth: int,
        alpha: float,
        beta: float,
        counter: list[int],
        pruned: list[int],
    ) -> float:
        counter[0] += 1
        if depth <= 0 or state.terminal:
            return self.evaluate_leaf(state)

        best_val = -math.inf
        personas = self._ordered_personas(state)
        for idx, p in enumerate(personas):
            if depth == 1:
                counter[0] += 1
                val = self._evaluate_after_persona(state, p)
            else:
                val = self._min_ab(state, p, depth - 1, alpha, beta, counter, pruned)
            if val > best_val:
                best_val = val
            if best_val > alpha:
                alpha = best_val
            if alpha >= beta:
                pruned[0] += len(personas) - idx - 1
                break
        return best_val

    def _min_ab(
        self,
        state: PlannerState,
        persona: int,
        depth: int,
        alpha: float,
        beta: float,
        counter: list[int],
        pruned: list[int],
    ) -> float:
        counter[0] += 1
        best_val = math.inf
        branches = self._ordered_attacker_branches(state, persona)
        for idx, (_, step_val, next_state) in enumerate(branches):
            if depth <= 1 or next_state.terminal:
                counter[0] += 1
                future = 0.0 if next_state.terminal else self.evaluate_leaf(next_state)
            else:
                if self.gamma > 0.0:
                    child_alpha = (
                        alpha if math.isinf(alpha) else (alpha - step_val) / self.gamma
                    )
                    child_beta = (
                        beta if math.isinf(beta) else (beta - step_val) / self.gamma
                    )
                else:
                    child_alpha = -math.inf
                    child_beta = math.inf
                future = self._max_ab(
                    next_state, depth - 1, child_alpha, child_beta, counter, pruned
                )
            val = step_val + self.gamma * future
            if val < best_val:
                best_val = val
            if best_val < beta:
                beta = best_val
            if beta <= alpha:
                pruned[0] += len(branches) - idx - 1
                break
        return best_val

    def minimax_alphabeta(
        self, state: PlannerState | Sequence[int], depth: int = 3
    ) -> SearchResult:
        """Run exact depth-limited Minimax WITH Alpha-Beta pruning."""
        st = self._coerce_state(state)
        t0 = time.perf_counter()
        counter = [1]  # Root node
        pruned = [0]
        values: dict[int, float] = {}

        if depth <= 0 or st.terminal:
            leaf_val = self.evaluate_leaf(st)
            for p in range(N_PERSONAS):
                values[p] = leaf_val
            elapsed = (time.perf_counter() - t0) * 1000.0
            return SearchResult(
                best_persona=0,
                best_value=leaf_val,
                persona_values=values,
                nodes_expanded=counter[0],
                pruned_branches=0,
                depth=depth,
                algorithm="minimax_alphabeta",
                elapsed_ms=elapsed,
            )

        alpha = -math.inf
        beta = math.inf
        best_persona = 0
        best_val = -math.inf

        for p in self._ordered_personas(st):
            if depth == 1:
                counter[0] += 1
                val = self._evaluate_after_persona(st, p)
            else:
                val = self._min_ab(st, p, depth - 1, alpha, beta, counter, pruned)
            values[p] = float(val)
            if val > best_val or (val == best_val and p < best_persona):
                best_val = val
                best_persona = p
            if best_val > alpha:
                alpha = best_val

        # Order dictionary keys 0..4 consistently
        ordered_values = {p: values[p] for p in range(N_PERSONAS)}
        elapsed = (time.perf_counter() - t0) * 1000.0
        return SearchResult(
            best_persona=best_persona,
            best_value=float(best_val),
            persona_values=ordered_values,
            nodes_expanded=counter[0],
            pruned_branches=pruned[0],
            depth=depth,
            algorithm="minimax_alphabeta",
            elapsed_ms=elapsed,
        )

    def persona_values(
        self,
        attacker_type: int,
        skill_bucket: int,
        step_bucket: int,
        suspicion_bucket: int,
        current_persona: int | None = None,
        depth: int = 3,
    ) -> np.ndarray:
        """Return exact depth-limited Minimax lookahead values for all 5 personas.

        Evaluates each candidate root persona with independent Alpha-Beta bounds
        `(-inf, +inf)` so every entry in the returned `(5,)` array is an exact
        minimax value (suitable for RL action biasing/ordering and MinimaxOnlyPolicy).
        """
        key = (
            int(attacker_type),
            int(skill_bucket),
            int(step_bucket),
            int(suspicion_bucket),
            None if current_persona is None else int(current_persona),
            int(depth),
        )
        cached = self._pv_cache.get(key)
        if cached is not None:
            return cached.copy()

        st = PlannerState(
            attacker_type=key[0],
            skill_bucket=key[1],
            step_bucket=key[2],
            suspicion_bucket=key[3],
            current_persona=key[4],
        )
        vals = np.empty(N_PERSONAS, dtype=np.float64)
        counter = [0]
        pruned = [0]

        for p in range(N_PERSONAS):
            if depth <= 0:
                vals[p] = self.evaluate_leaf(st)
            elif depth == 1:
                vals[p] = self._evaluate_after_persona(st, p)
            else:
                vals[p] = self._min_ab(st, p, depth - 1, -math.inf, math.inf, counter, pruned)

        self._pv_cache[key] = vals
        return vals.copy()

    def benchmark_pruning(
        self,
        depths: Sequence[int] = (1, 2, 3, 4),
        states: Sequence[PlannerState] | None = None,
    ) -> list[dict[str, Any]]:
        """Benchmark plain Minimax vs Alpha-Beta across depths and verify exact equivalence."""
        if states is None:
            states = [
                PlannerState(t, sk, st, su, cur)
                for t in range(N_ATTACKER_TYPES)
                for sk, st, su, cur in (
                    (0, 0, 0, None),
                    (1, 1, 1, 2),
                    (2, 1, 2, 1),
                )
            ]

        records: list[dict[str, Any]] = []
        for depth in depths:
            plain_nodes = 0
            ab_nodes = 0
            ab_pruned = 0
            plain_ms = 0.0
            ab_ms = 0.0
            max_diff = 0.0
            exact_matches = 0

            for state in states:
                res_plain = self.minimax_no_pruning(state, depth=depth)
                res_ab = self.minimax_alphabeta(state, depth=depth)
                diff = abs(res_plain.best_value - res_ab.best_value)
                max_diff = max(max_diff, diff)
                if math.isclose(res_plain.best_value, res_ab.best_value, rel_tol=1e-9, abs_tol=1e-9):
                    exact_matches += 1
                plain_nodes += res_plain.nodes_expanded
                ab_nodes += res_ab.nodes_expanded
                ab_pruned += res_ab.pruned_branches
                plain_ms += res_plain.elapsed_ms
                ab_ms += res_ab.elapsed_ms

            node_speedup = plain_nodes / max(1, ab_nodes)
            reduction_pct = 100.0 * (1.0 - ab_nodes / max(1, plain_nodes))
            time_speedup = plain_ms / max(1e-6, ab_ms)

            records.append(
                {
                    "depth": int(depth),
                    "num_states": len(states),
                    "plain_nodes_total": int(plain_nodes),
                    "alphabeta_nodes_total": int(ab_nodes),
                    "plain_nodes_mean": round(plain_nodes / len(states), 2),
                    "alphabeta_nodes_mean": round(ab_nodes / len(states), 2),
                    "pruned_branches_total": int(ab_pruned),
                    "node_speedup": round(float(node_speedup), 4),
                    "node_reduction_pct": round(float(reduction_pct), 2),
                    "plain_ms_total": round(float(plain_ms), 3),
                    "alphabeta_ms_total": round(float(ab_ms), 3),
                    "time_speedup": round(float(time_speedup), 4),
                    "max_abs_value_diff": float(max_diff),
                    "all_values_exact_match": exact_matches == len(states),
                }
            )
        return records


# ---------------------------------------------------------------------------
# 4. A* Decoy-Network Lure Placement (DecoyNetworkAStar)
# ---------------------------------------------------------------------------


@dataclass
class PathSearchResult:
    """Result of a graph search algorithm on the simulated enterprise decoy network."""

    algorithm: str
    start: str
    goal: str
    path: list[str]
    total_cost: float
    hop_count: int
    nodes_expanded: int
    expanded_order: list[str]


class DecoyNetworkAStar:
    """Simulated enterprise decoy network with A* search and choke-point lure placement.

    Nodes carry 2D topological coordinates `(tier_x, segment_y)`. Every directed edge
    `(u, v)` has traversal cost `cost >= euclidean(pos[u], pos[v])`, representing attacker
    lateral-movement effort plus IDS/firewall detection risk. Consequently, the Euclidean
    distance `h(u) = ||pos[u] - pos[goal]||_2` is provably admissible and consistent.
    """

    def __init__(self, graph: nx.DiGraph | None = None) -> None:
        self.graph: nx.DiGraph = graph if graph is not None else self.build_enterprise_graph()

    @staticmethod
    def build_enterprise_graph() -> nx.DiGraph:
        """Build a realistic 15-node simulated enterprise decoy topology."""
        g = nx.DiGraph()

        # (node_id, label, tier, pos=(x, y), role)
        nodes = [
            ("dmz_gateway", "DMZ Gateway", 0, (0.0, 2.0), "entry"),
            # Tier 1: DMZ services
            ("dmz_web", "DMZ Web Server", 1, (2.0, 3.2), "dmz"),
            ("dmz_ssh_bastion", "SSH Bastion", 1, (2.0, 2.0), "dmz"),
            ("dmz_vpn", "VPN Concentrator", 1, (2.0, 0.8), "dmz"),
            ("dmz_mail", "Mail Relay", 1, (1.8, -0.8), "dmz"),
            # Tier 2: Middleware, jump hosts, and peripheral decoy/side subnets
            ("app_server", "App Server", 2, (4.2, 3.4), "middleware"),
            ("ssh_jump_host", "SSH Jump Host", 2, (4.2, 2.1), "middleware"),
            ("ci_runner", "CI/CD Runner", 2, (4.2, 0.8), "middleware"),
            ("legacy_ftp", "Legacy FTP", 2, (3.4, -1.4), "peripheral"),
            ("archive_nas", "Archive NAS", 2, (4.8, -1.8), "peripheral"),
            # Tier 3: Internal subnet
            ("internal_db", "Internal DB", 3, (6.5, 3.1), "internal"),
            ("ad_controller", "AD Controller", 3, (6.5, 1.9), "internal"),
            ("file_server", "File Server", 3, (6.5, 0.7), "internal"),
            ("backup_vault", "Backup Vault", 3, (6.5, -0.7), "internal"),
            # Tier 4: Crown-jewel decoy lure target
            ("high_value_lure", "High-Value Lure", 4, (8.8, 2.0), "lure_target"),
        ]
        for nid, label, tier, pos, role in nodes:
            g.add_node(nid, label=label, tier=tier, pos=pos, role=role)

        # Directed lateral-movement edges with effort/risk multiplier >= 1.0
        # so edge cost = round(euclidean_dist * risk_multiplier, 2) >= euclidean_dist.
        raw_edges = [
            # Entry -> DMZ
            ("dmz_gateway", "dmz_web", 1.25),
            ("dmz_gateway", "dmz_ssh_bastion", 1.15),
            ("dmz_gateway", "dmz_vpn", 1.45),
            ("dmz_gateway", "dmz_mail", 1.05),  # Cheap decoy/side branch (tempts Dijkstra!)
            # Peripheral cheap side links away from goal (tempts Dijkstra, ignored by A*)
            ("dmz_mail", "legacy_ftp", 1.05),
            ("legacy_ftp", "archive_nas", 1.05),
            ("archive_nas", "backup_vault", 1.15),
            ("dmz_vpn", "legacy_ftp", 1.10),
            # Few-hop hardened shortcut (BFS picks this, but high firewall/IDS cost!)
            ("dmz_vpn", "ad_controller", 2.35),
            # DMZ -> Middleware / Jump hosts
            ("dmz_web", "app_server", 1.35),
            ("dmz_web", "ssh_jump_host", 1.25),
            ("dmz_ssh_bastion", "ssh_jump_host", 1.10),  # Primary low-friction choke point
            ("dmz_ssh_bastion", "ci_runner", 1.55),
            ("dmz_vpn", "ci_runner", 1.40),
            # Middleware -> Internal subnet
            ("app_server", "internal_db", 1.30),
            ("app_server", "ad_controller", 1.55),
            ("ssh_jump_host", "ad_controller", 1.12),  # Key lateral pivot
            ("ssh_jump_host", "internal_db", 1.35),
            ("ssh_jump_host", "file_server", 1.25),
            ("ci_runner", "file_server", 1.30),
            ("ci_runner", "backup_vault", 1.35),
            # Internal lateral links
            ("file_server", "ad_controller", 1.25),
            ("backup_vault", "file_server", 1.30),
            # Internal -> High-Value Lure target
            ("internal_db", "high_value_lure", 1.40),
            ("ad_controller", "high_value_lure", 1.12),
            ("file_server", "high_value_lure", 1.45),
            ("backup_vault", "high_value_lure", 1.65),
        ]

        for u, v, risk_mult in raw_edges:
            ux, uy = g.nodes[u]["pos"]
            vx, vy = g.nodes[v]["pos"]
            euclid = math.hypot(vx - ux, vy - uy)
            cost = round(euclid * risk_mult, 2)
            # Enforce admissibility invariant explicitly: cost >= euclid
            cost = max(cost, math.ceil(euclid * 100.0) / 100.0)
            g.add_edge(u, v, cost=cost, euclid=round(euclid, 3), risk_factor=risk_mult)

        return g

    def heuristic(self, node: str, goal: str) -> float:
        """Admissible & consistent Euclidean lower bound from `node` to `goal`."""
        x1, y1 = self.graph.nodes[node]["pos"]
        x2, y2 = self.graph.nodes[goal]["pos"]
        return float(math.hypot(x2 - x1, y2 - y1))

    def verify_heuristic_admissibility(self, goal: str = "high_value_lure") -> bool:
        """Check h(u) <= shortest_path_cost(u, goal) for all nodes reaching `goal`."""
        rev = self.graph.reverse(copy=False)
        true_dists = nx.single_source_dijkstra_path_length(rev, goal, weight="cost")
        for node, true_cost in true_dists.items():
            if self.heuristic(node, goal) > true_cost + 1e-9:
                return False
        return True

    def astar_search(
        self, start: str = "dmz_gateway", goal: str = "high_value_lure"
    ) -> PathSearchResult:
        """Find minimum-cost attacker path from `start` to `goal` using A* search."""
        open_heap: list[tuple[float, float, str]] = [(self.heuristic(start, goal), 0.0, start)]
        g_score: dict[str, float] = {start: 0.0}
        came_from: dict[str, str] = {}
        closed: set[str] = set()
        expanded_order: list[str] = []

        while open_heap:
            _, current_g, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            closed.add(current)
            expanded_order.append(current)

            if current == goal:
                path = self._reconstruct_path(came_from, current)
                return PathSearchResult(
                    algorithm="A*",
                    start=start,
                    goal=goal,
                    path=path,
                    total_cost=round(float(current_g), 4),
                    hop_count=len(path) - 1,
                    nodes_expanded=len(expanded_order),
                    expanded_order=expanded_order,
                )

            for neighbor in self.graph.successors(current):
                if neighbor in closed:
                    continue
                edge_cost = float(self.graph[current][neighbor]["cost"])
                tentative_g = current_g + edge_cost
                if tentative_g < g_score.get(neighbor, math.inf):
                    g_score[neighbor] = tentative_g
                    came_from[neighbor] = current
                    f_score = tentative_g + self.heuristic(neighbor, goal)
                    heapq.heappush(open_heap, (f_score, tentative_g, neighbor))

        raise nx.NetworkXNoPath(f"No path from {start!r} to {goal!r}")

    def dijkstra_search(
        self, start: str = "dmz_gateway", goal: str = "high_value_lure"
    ) -> PathSearchResult:
        """Find minimum-cost attacker path using Uniform-Cost / Dijkstra search (h=0)."""
        open_heap: list[tuple[float, str]] = [(0.0, start)]
        dist: dict[str, float] = {start: 0.0}
        came_from: dict[str, str] = {}
        closed: set[str] = set()
        expanded_order: list[str] = []

        while open_heap:
            current_g, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            closed.add(current)
            expanded_order.append(current)

            if current == goal:
                path = self._reconstruct_path(came_from, current)
                return PathSearchResult(
                    algorithm="Dijkstra",
                    start=start,
                    goal=goal,
                    path=path,
                    total_cost=round(float(current_g), 4),
                    hop_count=len(path) - 1,
                    nodes_expanded=len(expanded_order),
                    expanded_order=expanded_order,
                )

            for neighbor in self.graph.successors(current):
                if neighbor in closed:
                    continue
                edge_cost = float(self.graph[current][neighbor]["cost"])
                tentative_g = current_g + edge_cost
                if tentative_g < dist.get(neighbor, math.inf):
                    dist[neighbor] = tentative_g
                    came_from[neighbor] = current
                    heapq.heappush(open_heap, (tentative_g, neighbor))

        raise nx.NetworkXNoPath(f"No path from {start!r} to {goal!r}")

    def bfs_search(
        self, start: str = "dmz_gateway", goal: str = "high_value_lure"
    ) -> PathSearchResult:
        """Find fewest-hop path using unweighted BFS and compute its actual weighted cost."""
        queue: deque[str] = deque([start])
        visited: set[str] = {start}
        came_from: dict[str, str] = {}
        expanded_order: list[str] = []

        while queue:
            current = queue.popleft()
            expanded_order.append(current)
            if current == goal:
                path = self._reconstruct_path(came_from, current)
                weighted_cost = sum(
                    float(self.graph[u][v]["cost"]) for u, v in zip(path[:-1], path[1:])
                )
                return PathSearchResult(
                    algorithm="BFS",
                    start=start,
                    goal=goal,
                    path=path,
                    total_cost=round(float(weighted_cost), 4),
                    hop_count=len(path) - 1,
                    nodes_expanded=len(expanded_order),
                    expanded_order=expanded_order,
                )
            for neighbor in sorted(self.graph.successors(current)):
                if neighbor not in visited:
                    visited.add(neighbor)
                    came_from[neighbor] = current
                    queue.append(neighbor)

        raise nx.NetworkXNoPath(f"No path from {start!r} to {goal!r}")

    @staticmethod
    def _reconstruct_path(came_from: dict[str, str], current: str) -> list[str]:
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path

    def recommend_lure_placements(
        self,
        start: str = "dmz_gateway",
        goal: str = "high_value_lure",
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Rank intermediate choke-point nodes for strategic decoy/lure placement."""
        astar_res = self.astar_search(start, goal)
        opt_path_set = set(astar_res.path[1:-1])

        # Inspect top-5 shortest simple paths from start -> goal to measure intercept coverage
        top_paths: list[list[str]] = []
        for idx, path in enumerate(nx.shortest_simple_paths(self.graph, start, goal, weight="cost")):
            top_paths.append(path)
            if idx >= 4:
                break

        betweenness = nx.betweenness_centrality(self.graph, weight="cost", normalized=True)
        candidates: list[dict[str, Any]] = []

        for node in self.graph.nodes():
            if node in (start, goal):
                continue
            on_opt = node in opt_path_set
            coverage_count = sum(1 for p in top_paths if node in p[1:-1])
            coverage_ratio = coverage_count / max(1, len(top_paths))
            bc = float(betweenness.get(node, 0.0))
            tier = int(self.graph.nodes[node]["tier"])
            # Composite choke-point priority score
            choke_score = 0.45 * (1.0 if on_opt else 0.0) + 0.35 * coverage_ratio + 0.20 * bc

            # Recommend persona tailored to tier depth
            if tier == 1:
                rec_persona = "tarpit / realistic_server"
            elif tier == 2:
                rec_persona = "realistic_server"
            else:
                rec_persona = "high_value_lure"

            candidates.append(
                {
                    "node": node,
                    "label": self.graph.nodes[node]["label"],
                    "tier": tier,
                    "on_optimal_path": on_opt,
                    "top5_path_coverage": round(float(coverage_ratio), 3),
                    "weighted_betweenness": round(bc, 4),
                    "choke_point_score": round(float(choke_score), 4),
                    "recommended_decoy_role": rec_persona,
                }
            )

        candidates.sort(key=lambda item: (-item["choke_point_score"], item["tier"], item["node"]))
        return candidates[:top_k]

    def run_analysis(
        self,
        start: str = "dmz_gateway",
        goal: str = "high_value_lure",
        top_k: int = 3,
    ) -> dict[str, Any]:
        """Run full A* vs Dijkstra vs BFS comparison and choke-point lure analysis."""
        astar_res = self.astar_search(start, goal)
        dijkstra_res = self.dijkstra_search(start, goal)
        bfs_res = self.bfs_search(start, goal)
        nx_opt_cost = round(float(nx.shortest_path_length(self.graph, start, goal, weight="cost")), 4)
        lures = self.recommend_lure_placements(start, goal, top_k=top_k)

        return {
            "start": start,
            "goal": goal,
            "num_nodes": self.graph.number_of_nodes(),
            "num_edges": self.graph.number_of_edges(),
            "heuristic_admissible": self.verify_heuristic_admissibility(goal),
            "networkx_optimal_cost": nx_opt_cost,
            "astar_matches_optimal": math.isclose(astar_res.total_cost, nx_opt_cost, abs_tol=1e-6),
            "astar": asdict(astar_res),
            "dijkstra": asdict(dijkstra_res),
            "bfs": asdict(bfs_res),
            "astar_vs_dijkstra_expansion_ratio": round(
                dijkstra_res.nodes_expanded / max(1, astar_res.nodes_expanded), 4
            ),
            "recommended_lure_placements": lures,
        }


# ---------------------------------------------------------------------------
# 5. Visualization & Export Helpers
# ---------------------------------------------------------------------------


def plot_pruning_speedup(benchmark_records: list[dict[str, Any]], output_path: Path) -> None:
    """Save 2-panel plot of node expansions (log scale) and pruning speedup vs depth."""
    depths = [r["depth"] for r in benchmark_records]
    plain_nodes = [r["plain_nodes_total"] for r in benchmark_records]
    ab_nodes = [r["alphabeta_nodes_total"] for r in benchmark_records]
    speedups = [r["node_speedup"] for r in benchmark_records]
    reductions = [r["node_reduction_pct"] for r in benchmark_records]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)

    x = np.arange(len(depths))
    width = 0.36

    bars_plain = ax1.bar(
        x - width / 2, plain_nodes, width, label="Plain Minimax", color="#d95f02", edgecolor="#333333"
    )
    bars_ab = ax1.bar(
        x + width / 2, ab_nodes, width, label="Alpha-Beta Pruning", color="#1b9e77", edgecolor="#333333"
    )
    ax1.set_yscale("log")
    ax1.set_ylim(max(10, min(ab_nodes) * 0.5), max(plain_nodes) * 2.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"d = {d}" for d in depths])
    ax1.set_xlabel("Lookahead Search Depth (plies)")
    ax1.set_ylabel("Total Nodes Expanded (log scale)")
    ax1.set_title("Minimax vs. Alpha-Beta Node Expansions")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(frameon=True)

    for bar in bars_plain:
        h = bar.get_height()
        ax1.annotate(
            f"{int(h):,}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for bar in bars_ab:
        h = bar.get_height()
        ax1.annotate(
            f"{int(h):,}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax2.plot(depths, speedups, marker="o", linewidth=2.4, markersize=8, color="#2b5c8f", label="Node Speedup (x)")
    ax2.axhline(1.0, color="#888888", linestyle=":", linewidth=1.2, label="Baseline (1.0x)")
    ax2.set_xticks(depths)
    ax2.set_xticklabels([f"d = {d}" for d in depths])
    ax2.set_xlabel("Lookahead Search Depth (plies)")
    ax2.set_ylabel("Pruning Speedup (Plain / Alpha-Beta)")
    ax2.set_title("Alpha-Beta Pruning Speedup & Node Reduction")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.set_xlim(min(depths) - 0.35, max(depths) + 0.35)
    ax2.set_ylim(0.5, max(speedups) * 1.28 + 0.5)

    for d, sp, red in zip(depths, speedups, reductions):
        ax2.annotate(
            f"{sp:.2f}x\n(-{red:.1f}%)",
            xy=(d, sp),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1d3557",
        )
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle("DeceptiNet Stage 7 (CO1): Alpha-Beta Lookahead Efficiency", fontsize=12, fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_decoy_network_astar(
    network: DecoyNetworkAStar, analysis: dict[str, Any], output_path: Path
) -> None:
    """Save 2-panel visualization of A* optimal path, lure choke points, and search comparison."""
    g = network.graph
    pos = {n: g.nodes[n]["pos"] for n in g.nodes()}
    astar_path: list[str] = analysis["astar"]["path"]
    opt_edges = set(zip(astar_path[:-1], astar_path[1:]))
    lure_nodes = {item["node"] for item in analysis["recommended_lure_placements"]}

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [2.2, 1.0]}, dpi=150
    )

    # Background edges
    other_edges = [e for e in g.edges() if e not in opt_edges]
    nx.draw_networkx_edges(
        g,
        pos,
        edgelist=other_edges,
        ax=ax1,
        edge_color="#b0bec5",
        width=1.2,
        arrows=True,
        arrowsize=11,
        alpha=0.75,
        connectionstyle="arc3,rad=0.05",
    )
    # Optimal A* path edges
    nx.draw_networkx_edges(
        g,
        pos,
        edgelist=list(opt_edges),
        ax=ax1,
        edge_color="#d62828",
        width=3.2,
        arrows=True,
        arrowsize=16,
        connectionstyle="arc3,rad=0.05",
    )

    # Color nodes by role / choke-point status
    node_colors: list[str] = []
    node_edge_colors: list[str] = []
    node_sizes: list[int] = []
    for n in g.nodes():
        if n == analysis["start"]:
            node_colors.append("#457b9d")
            node_edge_colors.append("#1d3557")
            node_sizes.append(620)
        elif n == analysis["goal"]:
            node_colors.append("#e63946")
            node_edge_colors.append("#6a040f")
            node_sizes.append(720)
        elif n in lure_nodes:
            node_colors.append("#ffb703")
            node_edge_colors.append("#9a031e")
            node_sizes.append(660)
        else:
            node_colors.append("#dceefb")
            node_edge_colors.append("#5c6b73")
            node_sizes.append(480)

    nx.draw_networkx_nodes(
        g,
        pos,
        ax=ax1,
        node_color=node_colors,
        edgecolors=node_edge_colors,
        linewidths=2.0,
        node_size=node_sizes,
    )

    # Node labels offset cleanly above/below nodes for readability
    label_pos = {
        n: (x, y - 0.44 if y < -0.5 else y + 0.42)
        for n, (x, y) in pos.items()
    }
    labels = {n: g.nodes[n]["label"] for n in g.nodes()}
    nx.draw_networkx_labels(g, label_pos, labels=labels, font_size=7.8, font_weight="bold", ax=ax1)

    # Edge cost labels on optimal path & key branches
    edge_labels = {
        (u, v): f"{g[u][v]['cost']:.1f}"
        for u, v in g.edges()
        if (u, v) in opt_edges or g[u][v]["cost"] <= 3.0
    }
    nx.draw_networkx_edge_labels(
        g, pos, edge_labels=edge_labels, font_size=7, label_pos=0.48, ax=ax1
    )
    # Place the high-cost VPN->AD shortcut label slightly closer to VPN so it avoids CI/CD Runner
    nx.draw_networkx_edge_labels(
        g,
        pos,
        edge_labels={("dmz_vpn", "ad_controller"): f"{g['dmz_vpn']['ad_controller']['cost']:.1f}"},
        font_size=7,
        label_pos=0.30,
        ax=ax1,
    )

    # Legend proxies
    from matplotlib.lines import Line2D

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#457b9d", markeredgecolor="#1d3557", markersize=9, label="Entry (DMZ Gateway)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#ffb703", markeredgecolor="#9a031e", markersize=9, label="Recommended Lure Choke Point"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#e63946", markeredgecolor="#6a040f", markersize=9, label="High-Value Lure Target"),
        Line2D([0], [0], color="#d62828", lw=3.0, label=f"A* Optimal Path (cost={analysis['astar']['total_cost']:.2f})"),
    ]
    ax1.legend(handles=legend_handles, loc="lower left", fontsize=8, frameon=True)
    ax1.set_title("Simulated Enterprise Decoy Network & A* Optimal Attacker Path")
    ax1.set_axis_off()
    ax1.margins(0.14)

    # Right panel: A* vs Dijkstra vs BFS comparison
    algos = ["A*", "Dijkstra", "BFS"]
    expanded = [
        analysis["astar"]["nodes_expanded"],
        analysis["dijkstra"]["nodes_expanded"],
        analysis["bfs"]["nodes_expanded"],
    ]
    costs = [
        analysis["astar"]["total_cost"],
        analysis["dijkstra"]["total_cost"],
        analysis["bfs"]["total_cost"],
    ]
    x = np.arange(len(algos))
    w = 0.36
    b1 = ax2.bar(x - w / 2, expanded, w, label="Nodes Expanded", color="#2a9d8f", edgecolor="#333333")
    b2 = ax2.bar(x + w / 2, costs, w, label="Path Cost", color="#e76f51", edgecolor="#333333")
    ax2.set_xticks(x)
    ax2.set_xticklabels(algos)
    ax2.set_ylabel("Count / Traversal Cost")
    ax2.set_title("Search Efficiency & Cost")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(frameon=True, fontsize=8.5)

    for bar in b1:
        h = bar.get_height()
        ax2.annotate(
            f"{int(h)}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    for bar in b2:
        h = bar.get_height()
        ax2.annotate(
            f"{h:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    fig.suptitle("DeceptiNet Stage 7 (CO1): A* Decoy-Network Lure Placement", fontsize=12, fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_stage7_pipeline(
    results_dir: str | Path = "results/stage7",
    seed: int = 42,
    depths: Sequence[int] = (1, 2, 3, 4),
) -> dict[str, Any]:
    """Run complete Stage 7 planning benchmark, A* lure placement, and artifact export."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    planner = MinimaxPlanner(seed=seed)
    benchmark = planner.benchmark_pruning(depths=depths)

    # Compute representative lookahead persona values per CO4 attacker cluster
    persona_recs: dict[str, Any] = {}
    for t_id, t_name in ATTACKER_TYPES.items():
        vals = planner.persona_values(
            attacker_type=t_id,
            skill_bucket=1,
            step_bucket=0,
            suspicion_bucket=0,
            current_persona=None,
            depth=3,
        )
        best_p = int(np.argmax(vals))
        persona_recs[t_name] = {
            "attacker_type": t_id,
            "best_persona_id": best_p,
            "best_persona_name": PERSONAS[best_p],
            "values": {PERSONAS[p]: round(float(vals[p]), 4) for p in range(N_PERSONAS)},
        }

    network = DecoyNetworkAStar()
    astar_analysis = network.run_analysis(start="dmz_gateway", goal="high_value_lure", top_k=3)

    plot_pruning_speedup(benchmark, out_dir / "pruning_speedup.png")
    plot_decoy_network_astar(network, astar_analysis, out_dir / "decoy_network_astar.png")

    metrics: dict[str, Any] = {
        "stage": "Stage 7 (CO1): PEAS, Minimax Alpha-Beta Lookahead, and A* Lure Placement",
        "seed": int(seed),
        "peas": DECEPTINET_PEAS,
        "minimax_pruning_benchmark": benchmark,
        "persona_recommendations_depth3": persona_recs,
        "decoy_network_astar": astar_analysis,
        "artifacts": {
            "metrics_json": str(out_dir / "planner_metrics.json"),
            "pruning_speedup_png": str(out_dir / "pruning_speedup.png"),
            "decoy_network_astar_png": str(out_dir / "decoy_network_astar.png"),
        },
    }

    metrics_path = out_dir / "planner_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 7 (CO1): DeceptiNet Minimax Alpha-Beta planner & A* decoy lure placement."
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results/stage7",
        help="Directory to write planner_metrics.json and PNG figures.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Fixed random seed for deterministic planning runs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    metrics = run_stage7_pipeline(results_dir=args.results_dir, seed=args.seed)

    print("=== DeceptiNet Stage 7 (CO1) Planner Summary ===")
    print("Pruning Benchmark (Plain Minimax vs Alpha-Beta):")
    for row in metrics["minimax_pruning_benchmark"]:
        print(
            f"  d={row['depth']}: plain={row['plain_nodes_total']} nodes, "
            f"ab={row['alphabeta_nodes_total']} nodes, "
            f"speedup={row['node_speedup']:.2f}x (-{row['node_reduction_pct']:.1f}%), "
            f"exact_match={row['all_values_exact_match']}"
        )

    astar = metrics["decoy_network_astar"]
    print(
        f"A* Decoy Network: optimal_cost={astar['astar']['total_cost']:.2f} "
        f"(nx={astar['networkx_optimal_cost']:.2f}, match={astar['astar_matches_optimal']}), "
        f"expanded: A*={astar['astar']['nodes_expanded']} vs "
        f"Dijkstra={astar['dijkstra']['nodes_expanded']} vs BFS={astar['bfs']['nodes_expanded']}"
    )
    print(f"  Path: {' -> '.join(astar['astar']['path'])}")
    lures = [item["node"] for item in astar["recommended_lure_placements"]]
    print(f"  Recommended Lure Choke Points: {', '.join(lures)}")
    print(f"Artifacts saved to: {args.results_dir}")


if __name__ == "__main__":
    main()
