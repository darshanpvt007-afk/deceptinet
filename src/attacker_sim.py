"""Stage 4: Calibrated Markov attacker models for DeceptiNet.

Provides one stochastic Markov attacker model per CO4 attacker cluster
(C0..C5), calibrated against ``results/stage3/hybrid_cluster_profiles.csv``.
Exports both sampling transitions (for ``HoneypotEnv``) and analytical
transition/expected-reward helpers (for ``MinimaxPlanner``).

Defensive research only: purely abstract behavioral state transitions and
MITRE ATT&CK category labels, with no exploit code, malware, or network I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Shared Contract Constants (interlocks sim-env, shield, planner, rl-agent)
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

MITRE_CATEGORIES: tuple[str, ...] = (
    "TA0007_Discovery",
    "TA0011_Command_and_Control_Ingress_Tool_Transfer",
    "TA0002_Execution",
    "TA0003_Persistence",
    "TA0005_Defense_Evasion",
)

ATTACKER_MOVES: tuple[str, ...] = (
    "continue",
    "probe",
    "escalate",
    "outbound_attempt",
    "detect_decoy",
    "leave",
)

N_ATTACKER_TYPES: int = len(ATTACKER_TYPES)      # 6
N_SKILLS: int = len(SKILL_BUCKETS)               # 3
N_STEP_BUCKETS: int = len(STEP_BUCKETS)          # 3
N_SUSPICION_BUCKETS: int = len(SUSPICION_BUCKETS)  # 4
N_STATES: int = N_ATTACKER_TYPES * N_SKILLS * N_STEP_BUCKETS * N_SUSPICION_BUCKETS  # 216
N_ACTIONS: int = len(PERSONAS)                   # 5

DEFAULT_PROFILES_CSV: Path = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "stage3"
    / "hybrid_cluster_profiles.csv"
)


def step_to_bucket(step: int) -> int:
    """Map integer episode step (0-indexed) to STEP_BUCKETS index (0..2)."""
    if step <= 4:
        return 0
    if step <= 11:
        return 1
    return 2


def obs_to_index(obs: Sequence[int] | np.ndarray) -> int:
    """Encode (attacker_type, skill_bucket, step_bucket, suspicion_bucket) -> [0, 215]."""
    if len(obs) != 4:
        raise ValueError(f"Expected 4-element observation, got length {len(obs)}")
    t, sk, st, su = int(obs[0]), int(obs[1]), int(obs[2]), int(obs[3])
    if not (0 <= t < N_ATTACKER_TYPES):
        raise ValueError(f"attacker_type out of range [0, {N_ATTACKER_TYPES - 1}]: {t}")
    if not (0 <= sk < N_SKILLS):
        raise ValueError(f"skill_bucket out of range [0, {N_SKILLS - 1}]: {sk}")
    if not (0 <= st < N_STEP_BUCKETS):
        raise ValueError(f"step_bucket out of range [0, {N_STEP_BUCKETS - 1}]: {st}")
    if not (0 <= su < N_SUSPICION_BUCKETS):
        raise ValueError(f"suspicion_bucket out of range [0, {N_SUSPICION_BUCKETS - 1}]: {su}")
    return (((t * N_SKILLS + sk) * N_STEP_BUCKETS + st) * N_SUSPICION_BUCKETS + su)


def index_to_obs(index: int) -> tuple[int, int, int, int]:
    """Decode state index in [0, 215] -> (attacker_type, skill_bucket, step_bucket, suspicion_bucket)."""
    idx = int(index)
    if not (0 <= idx < N_STATES):
        raise ValueError(f"State index out of range [0, {N_STATES - 1}]: {idx}")
    su = idx % N_SUSPICION_BUCKETS
    rem = idx // N_SUSPICION_BUCKETS
    st = rem % N_STEP_BUCKETS
    rem //= N_STEP_BUCKETS
    sk = rem % N_SKILLS
    t = rem // N_SKILLS
    return (t, sk, st, su)


# ---------------------------------------------------------------------------
# Cluster Calibration Profiles (anchored to hybrid_cluster_profiles.csv)
# ---------------------------------------------------------------------------

# Embedded fallback matching results/stage3/hybrid_cluster_profiles.csv verbatim
_EMBEDDED_CLUSTER_STATS: dict[int, dict[str, float]] = {
    0: {
        "session_share": 0.1742,
        "num_commands": 7.5269,
        "duration_sec": 6.8335,
        "cmd_recon_count": 7.0645,
        "cmd_download_count": 0.0,
        "cmd_execute_count": 0.0,
        "cmd_persistence_count": 0.0027,
        "cmd_cleanup_count": 0.0,
        "num_outbound_requests": 0.0,
        "failed_login_ratio": 0.5514,
    },
    1: {
        "session_share": 0.1765,
        "num_commands": 11.2308,
        "duration_sec": 15.6726,
        "cmd_recon_count": 1.8302,
        "cmd_download_count": 0.0,
        "cmd_execute_count": 0.0,
        "cmd_persistence_count": 5.1406,
        "cmd_cleanup_count": 4.7666,
        "num_outbound_requests": 0.4801,
        "failed_login_ratio": 0.3590,
    },
    2: {
        "session_share": 0.1152,
        "num_commands": 0.0041,
        "duration_sec": 20.2978,
        "cmd_recon_count": 0.0,
        "cmd_download_count": 0.0,
        "cmd_execute_count": 0.0,
        "cmd_persistence_count": 0.0,
        "cmd_cleanup_count": 0.0,
        "num_outbound_requests": 0.0081,
        "failed_login_ratio": 0.0163,
    },
    3: {
        "session_share": 0.1905,
        "num_commands": 8.4791,
        "duration_sec": 13.1429,
        "cmd_recon_count": 1.4595,
        "cmd_download_count": 2.1744,
        "cmd_execute_count": 2.3243,
        "cmd_persistence_count": 0.0,
        "cmd_cleanup_count": 0.4128,
        "num_outbound_requests": 0.4447,
        "failed_login_ratio": 0.3309,
    },
    4: {
        "session_share": 0.1662,
        "num_commands": 11.1070,
        "duration_sec": 115.3382,
        "cmd_recon_count": 9.1944,
        "cmd_download_count": 0.0,
        "cmd_execute_count": 0.0056,
        "cmd_persistence_count": 1.2366,
        "cmd_cleanup_count": 0.0282,
        "num_outbound_requests": 1.7380,
        "failed_login_ratio": 0.3906,
    },
    5: {
        "session_share": 0.1774,
        "num_commands": 0.0317,
        "duration_sec": 3.1192,
        "cmd_recon_count": 0.0185,
        "cmd_download_count": 0.0,
        "cmd_execute_count": 0.0,
        "cmd_persistence_count": 0.0,
        "cmd_cleanup_count": 0.0,
        "num_outbound_requests": 0.0422,
        "failed_login_ratio": 0.9951,
    },
}

# Prior over skill buckets (low, medium, high) per CO4 attacker cluster
_CLUSTER_SKILL_PRIORS: dict[int, tuple[float, float, float]] = {
    0: (0.45, 0.35, 0.20),  # C0_recon_scanner: mostly automated scripts
    1: (0.15, 0.45, 0.40),  # C1_persistence_actor: structured post-auth playbooks
    2: (0.50, 0.35, 0.15),  # C2_auth_prober: mostly automated auth/banner probers
    3: (0.25, 0.45, 0.30),  # C3_malware_dropper: range from commodity to tailored loaders
    4: (0.10, 0.35, 0.55),  # C4_manual_explorer: interactive human operators
    5: (0.65, 0.25, 0.10),  # C5_brute_forcer: predominantly credential-stuffing bots
}

# Persona affinity table: engagement score in [0, 1] per (attacker_type, skill_bucket, persona).
# Deliberately structured so the optimal persona depends meaningfully on attacker type & skill:
#   - C0_recon_scanner: low -> weak_server(1); med/high -> realistic_server(2)
#   - C1_persistence_actor: low/med -> high_value_lure(3); high -> realistic_server(2)
#   - C2_auth_prober: all skills -> tarpit(4)  [high_value_lure(3) is policy-forbidden]
#   - C3_malware_dropper: low -> weak_server(1); med -> high_value_lure(3); high -> realistic_server(2)
#   - C4_manual_explorer: low/med -> high_value_lure(3); high -> realistic_server(2)
#   - C5_brute_forcer: all skills -> tarpit(4)  [high_value_lure(3) is policy-forbidden]
_ENGAGEMENT_TABLE: dict[int, dict[int, tuple[float, float, float, float, float]]] = {
    0: {  # C0_recon_scanner
        0: (0.22, 0.90, 0.72, 0.65, 0.25),
        1: (0.20, 0.62, 0.90, 0.68, 0.20),
        2: (0.28, 0.35, 0.92, 0.48, 0.15),
    },
    1: {  # C1_persistence_actor
        0: (0.18, 0.58, 0.76, 0.94, 0.16),
        1: (0.15, 0.48, 0.78, 0.93, 0.14),
        2: (0.18, 0.32, 0.92, 0.56, 0.12),
    },
    2: {  # C2_auth_prober
        0: (0.32, 0.56, 0.45, 0.40, 0.92),
        1: (0.30, 0.50, 0.46, 0.38, 0.91),
        2: (0.34, 0.42, 0.52, 0.32, 0.88),
    },
    3: {  # C3_malware_dropper
        0: (0.16, 0.92, 0.70, 0.82, 0.18),
        1: (0.15, 0.62, 0.78, 0.94, 0.15),
        2: (0.18, 0.34, 0.92, 0.54, 0.12),
    },
    4: {  # C4_manual_explorer
        0: (0.16, 0.52, 0.78, 0.95, 0.12),
        1: (0.14, 0.44, 0.80, 0.93, 0.10),
        2: (0.18, 0.26, 0.94, 0.52, 0.08),
    },
    5: {  # C5_brute_forcer
        0: (0.50, 0.38, 0.42, 0.35, 0.93),
        1: (0.48, 0.35, 0.44, 0.32, 0.91),
        2: (0.46, 0.30, 0.48, 0.28, 0.88),
    },
}

# Suspicion pressure in [-0.25, +0.55] per (attacker_type, skill_bucket, persona).
# Negative values dampen suspicion (authentic feel); high positive values raise suspicion rapidly.
_SUSPICION_PRESSURE_TABLE: dict[int, dict[int, tuple[float, float, float, float, float]]] = {
    0: {  # C0_recon_scanner
        0: (0.18, -0.05, -0.10, 0.08, 0.35),
        1: (0.22, 0.14, -0.12, 0.14, 0.40),
        2: (0.20, 0.32, -0.15, 0.30, 0.45),
    },
    1: {  # C1_persistence_actor
        0: (0.26, 0.10, -0.10, -0.04, 0.42),
        1: (0.28, 0.18, -0.12, 0.02, 0.46),
        2: (0.30, 0.36, -0.15, 0.32, 0.50),
    },
    2: {  # C2_auth_prober
        0: (0.12, 0.12, 0.05, 0.25, -0.12),
        1: (0.16, 0.18, 0.06, 0.30, -0.10),
        2: (0.20, 0.24, 0.04, 0.36, -0.06),
    },
    3: {  # C3_malware_dropper
        0: (0.25, -0.04, -0.08, 0.02, 0.38),
        1: (0.28, 0.15, -0.12, 0.00, 0.44),
        2: (0.30, 0.36, -0.15, 0.32, 0.48),
    },
    4: {  # C4_manual_explorer
        0: (0.30, 0.16, -0.10, -0.04, 0.48),
        1: (0.32, 0.24, -0.12, 0.02, 0.52),
        2: (0.35, 0.42, -0.16, 0.34, 0.55),
    },
    5: {  # C5_brute_forcer
        0: (0.06, 0.20, 0.10, 0.28, -0.14),
        1: (0.10, 0.24, 0.10, 0.32, -0.12),
        2: (0.14, 0.28, 0.08, 0.38, -0.08),
    },
}


@dataclass(frozen=True)
class AttackerProfile:
    """Calibrated behavioral parameters for one CO4 attacker cluster."""

    cluster_id: int
    label: str
    session_share: float
    skill_probs: tuple[float, float, float]
    mitre_weights: tuple[float, float, float, float, float]
    base_outbound_prob: float
    base_leave_prob: float
    cmd_rate_scale: float
    mean_commands: float
    duration_sec: float


@dataclass(frozen=True)
class AttackerStepOutcome:
    """Single-step output sampled from a Markov attacker model."""

    move: str
    commands_observed: int
    command_category: str | None
    next_suspicion_bucket: int
    detected_decoy: bool
    left_naturally: bool
    outbound_attempt: bool
    terminated: bool


def _calibrate_mitre_weights(cluster_id: int, stats: dict[str, float]) -> tuple[float, float, float, float, float]:
    """Derive normalized MITRE category probabilities from cluster command counts."""
    recon = max(0.0, float(stats.get("cmd_recon_count", 0.0)))
    download = max(0.0, float(stats.get("cmd_download_count", 0.0)))
    execute = max(0.0, float(stats.get("cmd_execute_count", 0.0)))
    persist = max(0.0, float(stats.get("cmd_persistence_count", 0.0)))
    cleanup = max(0.0, float(stats.get("cmd_cleanup_count", 0.0)))

    total = recon + download + execute + persist + cleanup
    if total > 0.25:
        # Blend empirical category distribution with small Dirichlet smoothing so
        # extended engagement can surface secondary tactics while staying faithful
        # to the Stage 3 cluster counts.
        raw = np.array([recon, download, execute, persist, cleanup], dtype=float)
        empirical = raw / raw.sum()
        prior = np.array([0.30, 0.15, 0.20, 0.18, 0.17], dtype=float)
        weights = 0.80 * empirical + 0.20 * prior
    else:
        # Auth probers (C2) and brute-forcers (C5) have near-zero post-auth shell commands;
        # when engaged by a tarpit/weak server they emit auth/discovery probes first.
        if cluster_id == 2:
            weights = np.array([0.58, 0.06, 0.18, 0.08, 0.10], dtype=float)
        else:
            weights = np.array([0.54, 0.06, 0.20, 0.08, 0.12], dtype=float)

    weights = weights / weights.sum()
    return tuple(float(x) for x in weights)


def load_calibrated_profiles(
    csv_path: str | Path | None = None,
) -> dict[int, AttackerProfile]:
    """Load and calibrate the 6 CO4 attacker profiles from Stage 3 CSV (with fallback)."""
    path = Path(csv_path) if csv_path is not None else DEFAULT_PROFILES_CSV
    stats_by_id: dict[int, dict[str, float]] = {
        cid: dict(vals) for cid, vals in _EMBEDDED_CLUSTER_STATS.items()
    }

    if path.exists():
        df = pd.read_csv(path)
        for _, row in df.iterrows():
            cid = int(row["cluster_id"])
            if cid in stats_by_id:
                for col in stats_by_id[cid]:
                    if col in df.columns and pd.notna(row[col]):
                        stats_by_id[cid][col] = float(row[col])

    # Normalize session shares
    raw_shares = np.array(
        [max(1e-4, stats_by_id[cid]["session_share"]) for cid in range(N_ATTACKER_TYPES)],
        dtype=float,
    )
    shares = raw_shares / raw_shares.sum()

    profiles: dict[int, AttackerProfile] = {}
    for cid in range(N_ATTACKER_TYPES):
        st = stats_by_id[cid]
        outbound_mean = max(0.0, float(st["num_outbound_requests"]))
        duration = max(1.0, float(st["duration_sec"]))
        mean_cmds = max(0.0, float(st["num_commands"]))

        # Calibrate per-step outbound probability from empirical num_outbound_requests
        base_outbound = float(np.clip(0.006 + 0.032 * np.log1p(outbound_mean * 2.0), 0.006, 0.065))

        # Calibrate baseline natural leave probability inversely with session duration
        # C5 (3.1s) leaves faster naturally than C4 (115.3s) unless engaged by optimal persona
        base_leave = float(np.clip(0.075 - 0.011 * np.log1p(duration), 0.018, 0.060))

        # Command output intensity calibrated from cluster activity (bots still emit
        # observable probe telemetry when engaged on tarpit/weak_server)
        cmd_scale = float(np.clip(0.85 + 0.04 * min(mean_cmds, 12.0), 0.85, 1.35))

        profiles[cid] = AttackerProfile(
            cluster_id=cid,
            label=ATTACKER_TYPES[cid],
            session_share=float(shares[cid]),
            skill_probs=_CLUSTER_SKILL_PRIORS[cid],
            mitre_weights=_calibrate_mitre_weights(cid, st),
            base_outbound_prob=base_outbound,
            base_leave_prob=base_leave,
            cmd_rate_scale=cmd_scale,
            mean_commands=mean_cmds,
            duration_sec=duration,
        )

    return profiles


class MarkovAttackerModel:
    """Markov behavioral model for a single CO4 attacker cluster."""

    def __init__(self, profile: AttackerProfile) -> None:
        self.profile = profile
        self.attacker_type = profile.cluster_id

    def engagement_score(self, skill_bucket: int, persona: int) -> float:
        """Return engagement affinity in [0, 1] for (skill_bucket, persona)."""
        return float(_ENGAGEMENT_TABLE[self.attacker_type][int(skill_bucket)][int(persona)])

    def suspicion_pressure(self, skill_bucket: int, persona: int) -> float:
        """Return suspicion pressure for (skill_bucket, persona)."""
        return float(_SUSPICION_PRESSURE_TABLE[self.attacker_type][int(skill_bucket)][int(persona)])

    def move_probabilities(
        self,
        skill_bucket: int,
        step_bucket: int,
        suspicion_bucket: int,
        persona: int,
    ) -> dict[str, float]:
        """Compute exact transition probabilities over the 6 ATTACKER_MOVES."""
        sk = int(skill_bucket)
        st = int(step_bucket)
        su = int(suspicion_bucket)
        p = int(persona)

        eng = self.engagement_score(sk, p)
        pressure = self.suspicion_pressure(sk, p)

        # Decoy detection rises strongly with suspicion and attacker skill
        base_detect_by_su = (0.004, 0.025, 0.14, 0.40)[su]
        skill_mult = (0.75, 1.0, 1.30)[sk]
        mismatch_boost = max(0.0, pressure) * (0.16 if su >= 1 else 0.04)
        p_detect = float(np.clip(base_detect_by_su * skill_mult + mismatch_boost, 0.003, 0.70))

        # Natural leave rises with step_bucket and drops strongly when well-engaged
        step_leave_add = (0.0, 0.02, 0.055)[st]
        p_leave = float(
            np.clip(
                self.profile.base_leave_prob + step_leave_add + 0.26 * (1.0 - eng),
                0.015,
                0.50,
            )
        )

        # Outbound attempt rate calibrated to cluster profile and persona exposure
        persona_outbound_mult = (0.45, 1.10, 1.0, 1.20, 0.50)[p]
        p_outbound = float(
            np.clip(
                self.profile.base_outbound_prob * persona_outbound_mult * (0.5 + 0.65 * eng),
                0.004,
                0.12,
            )
        )

        # Cap terminal + outbound mass so active moves remain valid probabilities
        non_active = p_detect + p_leave + p_outbound
        if non_active > 0.92:
            scale = 0.92 / non_active
            p_detect *= scale
            p_leave *= scale
            p_outbound *= scale
            non_active = p_detect + p_leave + p_outbound

        active_mass = max(0.0, 1.0 - non_active)

        # Split active mass across continue / probe / escalate based on engagement & step
        escalate_share = float(np.clip(0.12 + 0.36 * eng + 0.06 * st, 0.08, 0.55))
        probe_share = float(np.clip(0.32 + 0.08 * (1.0 - st / 2.0), 0.20, 0.45))
        continue_share = max(0.10, 1.0 - escalate_share - probe_share)
        norm = continue_share + probe_share + escalate_share

        probs = {
            "continue": active_mass * (continue_share / norm),
            "probe": active_mass * (probe_share / norm),
            "escalate": active_mass * (escalate_share / norm),
            "outbound_attempt": p_outbound,
            "detect_decoy": p_detect,
            "leave": p_leave,
        }
        # Exact normalization guard
        total = sum(probs.values())
        return {k: float(v / total) for k, v in probs.items()}

    def suspicion_transition_probabilities(
        self,
        skill_bucket: int,
        suspicion_bucket: int,
        persona: int,
    ) -> dict[int, float]:
        """Compute exact next-suspicion_bucket probabilities over {0, 1, 2, 3}."""
        sk = int(skill_bucket)
        su = int(suspicion_bucket)
        p = int(persona)

        pressure = self.suspicion_pressure(sk, p)
        skill_delta = (-0.04, 0.0, 0.07)[sk]
        eff = pressure + skill_delta

        # Probabilities of moving -1, 0, +1, +2 suspicion buckets
        if eff <= 0.0:
            p_down = float(np.clip(-eff * 1.6, 0.05, 0.35)) if su > 0 else 0.0
            p_up1 = float(np.clip(0.06 + max(0.0, eff + 0.16) * 0.35, 0.04, 0.14))
            p_up2 = 0.0
        else:
            p_down = 0.03 if (su > 0 and eff < 0.12) else 0.0
            p_up1 = float(np.clip(0.14 + eff * 0.85, 0.12, 0.58))
            p_up2 = float(np.clip(max(0.0, eff - 0.16) * 0.45, 0.0, 0.22))

        p_stay = max(0.05, 1.0 - p_down - p_up1 - p_up2)
        norm = p_down + p_stay + p_up1 + p_up2
        p_down /= norm
        p_stay /= norm
        p_up1 /= norm
        p_up2 /= norm

        dist: dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
        dist[max(0, su - 1)] += p_down
        dist[su] += p_stay
        dist[min(N_SUSPICION_BUCKETS - 1, su + 1)] += p_up1
        dist[min(N_SUSPICION_BUCKETS - 1, su + 2)] += p_up2

        total = sum(dist.values())
        return {k: float(v / total) for k, v in dist.items()}

    def expected_commands(self, move: str, skill_bucket: int, persona: int) -> float:
        """Return expected number of commands observed for a given move & persona."""
        if move in ("detect_decoy", "leave"):
            return 0.0
        eng = self.engagement_score(skill_bucket, persona)
        base_by_move = {
            "continue": 0.45 + 1.35 * eng,
            "probe": 0.55 + 1.45 * eng,
            "escalate": 0.80 + 1.70 * eng,
            "outbound_attempt": 0.60 + 0.80 * eng,
        }
        return float(base_by_move[move] * self.profile.cmd_rate_scale)

    def mitre_category_probabilities(self, move: str, persona: int) -> dict[str, float]:
        """Return distribution over MITRE_CATEGORIES emitted on a command-bearing move."""
        base = np.array(self.profile.mitre_weights, dtype=float)
        if move == "probe":
            # Probing skews slightly toward Discovery
            shift = np.array([1.45, 0.85, 0.95, 0.85, 0.90], dtype=float)
        elif move == "escalate":
            # Escalation unlocks non-Discovery advanced tactics
            shift = np.array([0.65, 1.35, 1.35, 1.35, 1.30], dtype=float)
        elif move == "outbound_attempt":
            # Outbound attempts skew toward C2/Ingress Tool Transfer and Execution
            shift = np.array([0.55, 1.90, 1.35, 0.80, 0.90], dtype=float)
        else:
            shift = np.ones(len(MITRE_CATEGORIES), dtype=float)

        # High-value lure and realistic server encourage slightly broader tactic diversity
        if persona in (2, 3):
            weights = 0.85 * (base * shift) + 0.15 * np.full(len(MITRE_CATEGORIES), 0.2)
        else:
            weights = base * shift

        weights = weights / weights.sum()
        return {cat: float(weights[i]) for i, cat in enumerate(MITRE_CATEGORIES)}

    def expected_step_reward(
        self,
        skill_bucket: int,
        step_bucket: int,
        suspicion_bucket: int,
        persona: int,
        seen_techniques_count: int = 0,
        is_switch: bool = False,
    ) -> float:
        """Analytical one-step expected reward (excluding safety-rule violations).

        Matches HoneypotEnv's reward formula:
          +1.0 * commands_observed
          +2.0 * P(new MITRE category observed)
          -5.0 * P(detect_decoy)
          -0.5 * is_switch
        """
        m_probs = self.move_probabilities(skill_bucket, step_bucket, suspicion_bucket, persona)
        remaining_frac = max(0.0, (len(MITRE_CATEGORIES) - int(seen_techniques_count)) / len(MITRE_CATEGORIES))

        exp_reward = -0.5 if is_switch else 0.0
        for move, prob in m_probs.items():
            if move == "detect_decoy":
                exp_reward += prob * (-5.0)
            elif move == "leave":
                continue
            else:
                exp_cmds = self.expected_commands(move, skill_bucket, persona)
                # Probability at least 1 command is emitted and reveals a new MITRE category
                p_has_cmd = float(np.clip(exp_cmds, 0.0, 1.0))
                exp_new_tech = p_has_cmd * remaining_frac
                exp_reward += prob * (1.0 * exp_cmds + 2.0 * exp_new_tech)
        return float(exp_reward)

    def transition_distribution(
        self,
        skill_bucket: int,
        step_bucket: int,
        suspicion_bucket: int,
        persona: int,
        seen_techniques_count: int = 0,
        is_switch: bool = False,
    ) -> list[dict[str, Any]]:
        """Return structured transition outcomes for lookahead planning (MinimaxPlanner)."""
        m_probs = self.move_probabilities(skill_bucket, step_bucket, suspicion_bucket, persona)
        su_probs = self.suspicion_transition_probabilities(skill_bucket, suspicion_bucket, persona)
        remaining_frac = max(0.0, (len(MITRE_CATEGORIES) - int(seen_techniques_count)) / len(MITRE_CATEGORIES))
        switch_pen = -0.5 if is_switch else 0.0

        outcomes: list[dict[str, Any]] = []
        for move in ATTACKER_MOVES:
            prob = m_probs[move]
            terminal = move in ("detect_decoy", "leave")
            if move == "detect_decoy":
                exp_r = -5.0 + switch_pen
            elif move == "leave":
                exp_r = switch_pen
            else:
                exp_cmds = self.expected_commands(move, skill_bucket, persona)
                p_has_cmd = float(np.clip(exp_cmds, 0.0, 1.0))
                exp_r = 1.0 * exp_cmds + 2.0 * p_has_cmd * remaining_frac + switch_pen

            outcomes.append(
                {
                    "move": move,
                    "prob": float(prob),
                    "expected_reward": float(exp_r),
                    "terminal": terminal,
                    "next_suspicion_probs": dict(su_probs),
                }
            )
        return outcomes

    def step(
        self,
        skill_bucket: int,
        step_bucket: int,
        suspicion_bucket: int,
        persona: int,
        rng: np.random.Generator,
    ) -> AttackerStepOutcome:
        """Sample a single stochastic attacker transition."""
        m_probs = self.move_probabilities(skill_bucket, step_bucket, suspicion_bucket, persona)
        move_weights = np.array([m_probs[m] for m in ATTACKER_MOVES], dtype=float)
        move_weights /= move_weights.sum()
        move = str(ATTACKER_MOVES[int(rng.choice(len(ATTACKER_MOVES), p=move_weights))])

        su_probs = self.suspicion_transition_probabilities(skill_bucket, suspicion_bucket, persona)
        su_weights = np.array([su_probs[i] for i in range(N_SUSPICION_BUCKETS)], dtype=float)
        su_weights /= su_weights.sum()
        next_su = int(rng.choice(N_SUSPICION_BUCKETS, p=su_weights))

        if move == "detect_decoy":
            return AttackerStepOutcome(
                move=move,
                commands_observed=0,
                command_category=None,
                next_suspicion_bucket=N_SUSPICION_BUCKETS - 1,
                detected_decoy=True,
                left_naturally=False,
                outbound_attempt=False,
                terminated=True,
            )

        if move == "leave":
            return AttackerStepOutcome(
                move=move,
                commands_observed=0,
                command_category=None,
                next_suspicion_bucket=next_su,
                detected_decoy=False,
                left_naturally=True,
                outbound_attempt=False,
                terminated=True,
            )

        # Active command-emitting move: sample discrete command count centered on expected_commands
        exp_cmds = self.expected_commands(move, skill_bucket, persona)
        lo = int(np.floor(exp_cmds))
        frac = exp_cmds - lo
        cmds = lo + (1 if float(rng.random()) < frac else 0)
        # Ensure active moves almost always log at least 1 command when expected >= 0.8
        if cmds == 0 and exp_cmds >= 0.8:
            cmds = 1

        category: str | None = None
        if cmds > 0:
            cat_probs = self.mitre_category_probabilities(move, persona)
            cat_weights = np.array([cat_probs[c] for c in MITRE_CATEGORIES], dtype=float)
            cat_weights /= cat_weights.sum()
            category = str(MITRE_CATEGORIES[int(rng.choice(len(MITRE_CATEGORIES), p=cat_weights))])

        return AttackerStepOutcome(
            move=move,
            commands_observed=int(cmds),
            command_category=category,
            next_suspicion_bucket=next_su,
            detected_decoy=False,
            left_naturally=False,
            outbound_attempt=(move == "outbound_attempt"),
            terminated=False,
        )


class AttackerSimulator:
    """Population of 6 calibrated Markov attacker models (one per CO4 cluster)."""

    def __init__(self, profiles_csv: str | Path | None = None) -> None:
        self.profiles: dict[int, AttackerProfile] = load_calibrated_profiles(profiles_csv)
        self.models: dict[int, MarkovAttackerModel] = {
            cid: MarkovAttackerModel(prof) for cid, prof in self.profiles.items()
        }
        shares = np.array(
            [self.profiles[cid].session_share for cid in range(N_ATTACKER_TYPES)],
            dtype=float,
        )
        self.type_prior: np.ndarray = shares / shares.sum()

    def get_model(self, attacker_type: int) -> MarkovAttackerModel:
        """Return the MarkovAttackerModel for the requested CO4 cluster id (0..5)."""
        t = int(attacker_type)
        if t not in self.models:
            raise ValueError(f"Unknown attacker_type: {t}")
        return self.models[t]

    def sample_attacker(self, rng: np.random.Generator) -> tuple[int, int]:
        """Sample (attacker_type, skill_bucket) from the calibrated population prior."""
        attacker_type = int(rng.choice(N_ATTACKER_TYPES, p=self.type_prior))
        skill_probs = np.array(self.profiles[attacker_type].skill_probs, dtype=float)
        skill_probs /= skill_probs.sum()
        skill_bucket = int(rng.choice(N_SKILLS, p=skill_probs))
        return attacker_type, skill_bucket

    def move_probabilities(
        self,
        attacker_type: int,
        skill_bucket: int,
        step_bucket: int,
        suspicion_bucket: int,
        persona: int,
    ) -> dict[str, float]:
        return self.get_model(attacker_type).move_probabilities(
            skill_bucket, step_bucket, suspicion_bucket, persona
        )

    def suspicion_transition_probabilities(
        self,
        attacker_type: int,
        skill_bucket: int,
        suspicion_bucket: int,
        persona: int,
    ) -> dict[int, float]:
        return self.get_model(attacker_type).suspicion_transition_probabilities(
            skill_bucket, suspicion_bucket, persona
        )

    def expected_step_reward(
        self,
        attacker_type: int,
        skill_bucket: int,
        step_bucket: int,
        suspicion_bucket: int,
        persona: int,
        seen_techniques_count: int = 0,
        is_switch: bool = False,
    ) -> float:
        return self.get_model(attacker_type).expected_step_reward(
            skill_bucket,
            step_bucket,
            suspicion_bucket,
            persona,
            seen_techniques_count=seen_techniques_count,
            is_switch=is_switch,
        )

    def transition_distribution(
        self,
        attacker_type: int,
        skill_bucket: int,
        step_bucket: int,
        suspicion_bucket: int,
        persona: int,
        seen_techniques_count: int = 0,
        is_switch: bool = False,
    ) -> list[dict[str, Any]]:
        return self.get_model(attacker_type).transition_distribution(
            skill_bucket,
            step_bucket,
            suspicion_bucket,
            persona,
            seen_techniques_count=seen_techniques_count,
            is_switch=is_switch,
        )

    def step(
        self,
        attacker_type: int,
        skill_bucket: int,
        step_bucket: int,
        suspicion_bucket: int,
        persona: int,
        rng: np.random.Generator,
    ) -> AttackerStepOutcome:
        return self.get_model(attacker_type).step(
            skill_bucket, step_bucket, suspicion_bucket, persona, rng
        )
