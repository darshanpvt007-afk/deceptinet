"""Stage 8: Multi-seed Baselines, Ablations, Confidence Intervals, and Significance Tests.

Runs the full Section 12 baseline suite and Section 13 ablation study for DeceptiNet
across 5 fixed seeds (42, 101, 202, 303, 404), computing 95% Student-t confidence
intervals and paired Wilcoxon signed-rank tests, and exporting CSVs, JSON, and 4 plots
under `results/stage8/`.

Defensive research only: strictly offline on the simulated HoneypotEnv with fixed seeds
and zero live network connections.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/deceptinet_mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.agent import (
    N_ACTIONS,
    BasePolicy,
    FixedPersonaPolicy,
    MinimaxOnlyPolicy,
    RandomPolicy,
    RuleBasedPolicy,
    TabularQLearningAgent,
    TabularSARSAAgent,
    evaluate_policy,
    train_agent,
)
from src.attacker_sim import AttackerSimulator
from src.env import HoneypotEnv
from src.planner import MinimaxPlanner
from src.shield import SafetyShield

SEEDS: tuple[int, ...] = (42, 101, 202, 303, 404)
DEFAULT_TRAIN_EPISODES: int = 2500
DEFAULT_EVAL_EPISODES: int = 300
DEFAULT_PLANNER_DEPTH: int = 2
DEFAULT_PLANNER_BIAS_WEIGHT: float = 2.0
DEFAULT_ALPHA: float = 0.15
DEFAULT_GAMMA: float = 0.95
DEFAULT_EPSILON_DECAY: float = 0.997
DEFAULT_EPSILON_END: float = 0.02

DEFAULT_STAGE3_METRICS_PATH = Path("results/stage3/classifier_metrics.json")

# Fallback empirical error rates from Stage 3 (hybrid_attacker_type best test_accuracy)
# used only if results/stage3/classifier_metrics.json is unavailable in isolated tests.
FALLBACK_STAGE3_NOISE: dict[int, dict[str, Any]] = {
    3: {"k": 3, "best_model": "cart", "test_accuracy": 0.9369, "test_macro_f1": 0.9398, "profile_noise": 0.0631},
    5: {"k": 5, "best_model": "naive_bayes", "test_accuracy": 0.9883, "test_macro_f1": 0.9875, "profile_noise": 0.0117},
    10: {"k": 10, "best_model": "cart", "test_accuracy": 0.9907, "test_macro_f1": 0.9897, "profile_noise": 0.0093},
}

SUMMARY_METRICS: tuple[str, ...] = (
    "mean_reward",
    "mean_steps",
    "mean_commands",
    "mean_unique_techniques",
    "detection_rate",
    "violations_attempted_per_ep",
    "violations_unblocked_per_ep",
    "outbound_blocked_rate",
    "convergence_episode",
)

BASELINES_ORDER: tuple[str, ...] = (
    "Full_DeceptiNet",
    "SARSA_DeceptiNet",
    "RuleBasedPolicy",
    "Fixed_P0_minimal_banner",
    "Fixed_P1_weak_server",
    "Fixed_P2_realistic_server",
    "Fixed_P3_high_value_lure",
    "Fixed_P4_tarpit",
    "RandomPolicy",
)

ABLATIONS_ORDER: tuple[str, ...] = (
    "Full_DeceptiNet",
    "Ablation_No_Profiling",
    "Ablation_No_Minimax",
    "Ablation_No_Shield",
    "Ablation_Soft_Penalty_Only",
    "Ablation_No_RL_MinimaxOnly",
)

VARY_K_ORDER: tuple[str, ...] = (
    "Full_DeceptiNet",
    "Ablation_Vary_k10",
    "Ablation_Vary_k5",
    "Ablation_Vary_k3",
)

CURVE_VARIANTS: tuple[str, ...] = (
    "Full_DeceptiNet",
    "SARSA_DeceptiNet",
    "Ablation_No_Minimax",
    "Ablation_No_Profiling",
)


@dataclass(frozen=True)
class VariantSpec:
    """Configuration describing one baseline or ablation experimental variant."""

    name: str
    group: str
    shielded: bool
    enforce_shield: bool
    soft_penalty_only: bool
    profile_noise: float
    is_rl: bool
    description: str
    k_prefix: int | None = None


def load_stage3_profile_noise(
    metrics_path: str | Path = DEFAULT_STAGE3_METRICS_PATH,
) -> dict[int, dict[str, Any]]:
    """Read Stage 3 best attacker-type test accuracy per prefix k and compute `1 - accuracy`."""
    path = Path(metrics_path)
    if not path.exists():
        return {k: dict(v) for k, v in FALLBACK_STAGE3_NOISE.items()}

    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw.get("hybrid_attacker_type", [])
    by_k: dict[int, list[dict[str, Any]]] = {}
    for entry in rows:
        k_val = int(entry["k"])
        by_k.setdefault(k_val, []).append(entry)

    out: dict[int, dict[str, Any]] = {}
    for k_val in (3, 5, 10):
        candidates = by_k.get(k_val, [])
        if not candidates:
            out[k_val] = dict(FALLBACK_STAGE3_NOISE[k_val])
            continue
        best = max(candidates, key=lambda r: (float(r["test_accuracy"]), float(r.get("test_macro_f1", 0.0))))
        acc = float(best["test_accuracy"])
        out[k_val] = {
            "k": k_val,
            "best_model": str(best["model"]),
            "test_accuracy": acc,
            "test_macro_f1": float(best.get("test_macro_f1", 0.0)),
            "profile_noise": float(round(max(0.0, 1.0 - acc), 6)),
        }
    return out


def build_variant_specs(stage3_noise: dict[int, dict[str, Any]]) -> dict[str, VariantSpec]:
    """Construct the complete catalog of Section 12 baselines and Section 13 ablations."""
    specs = [
        VariantSpec(
            name="Full_DeceptiNet",
            group="baseline",
            shielded=True,
            enforce_shield=True,
            soft_penalty_only=False,
            profile_noise=0.0,
            is_rl=True,
            description="Profile + Alpha-Beta Lookahead (d=2) + Q-Learning + Hard SafetyShield",
        ),
        VariantSpec(
            name="SARSA_DeceptiNet",
            group="baseline",
            shielded=True,
            enforce_shield=True,
            soft_penalty_only=False,
            profile_noise=0.0,
            is_rl=True,
            description="Profile + Alpha-Beta Lookahead (d=2) + SARSA + Hard SafetyShield",
        ),
        VariantSpec(
            name="RuleBasedPolicy",
            group="baseline",
            shielded=True,
            enforce_shield=True,
            soft_penalty_only=False,
            profile_noise=0.0,
            is_rl=False,
            description="Hand-written attacker-type -> persona mapping + Hard SafetyShield",
        ),
        VariantSpec(
            name="Fixed_P0_minimal_banner",
            group="baseline",
            shielded=True,
            enforce_shield=True,
            soft_penalty_only=False,
            profile_noise=0.0,
            is_rl=False,
            description="Static P0 (minimal_banner) + Hard SafetyShield",
        ),
        VariantSpec(
            name="Fixed_P1_weak_server",
            group="baseline",
            shielded=True,
            enforce_shield=True,
            soft_penalty_only=False,
            profile_noise=0.0,
            is_rl=False,
            description="Static P1 (weak_server) + Hard SafetyShield",
        ),
        VariantSpec(
            name="Fixed_P2_realistic_server",
            group="baseline",
            shielded=True,
            enforce_shield=True,
            soft_penalty_only=False,
            profile_noise=0.0,
            is_rl=False,
            description="Static P2 (realistic_server) + Hard SafetyShield",
        ),
        VariantSpec(
            name="Fixed_P3_high_value_lure",
            group="baseline",
            shielded=True,
            enforce_shield=True,
            soft_penalty_only=False,
            profile_noise=0.0,
            is_rl=False,
            description="Static P3 (high_value_lure) + Hard SafetyShield",
        ),
        VariantSpec(
            name="Fixed_P4_tarpit",
            group="baseline",
            shielded=True,
            enforce_shield=True,
            soft_penalty_only=False,
            profile_noise=0.0,
            is_rl=False,
            description="Static P4 (tarpit) + Hard SafetyShield",
        ),
        VariantSpec(
            name="RandomPolicy",
            group="baseline",
            shielded=True,
            enforce_shield=True,
            soft_penalty_only=False,
            profile_noise=0.0,
            is_rl=False,
            description="Uniform random persona selection + Hard SafetyShield",
        ),
        VariantSpec(
            name="Ablation_No_Profiling",
            group="ablation",
            shielded=True,
            enforce_shield=True,
            soft_penalty_only=False,
            profile_noise=0.0,
            is_rl=True,
            description="Q-Learning with ignore_profile=True (12 states) + Hard SafetyShield",
        ),
        VariantSpec(
            name="Ablation_No_Minimax",
            group="ablation",
            shielded=True,
            enforce_shield=True,
            soft_penalty_only=False,
            profile_noise=0.0,
            is_rl=True,
            description="Profile + Q-Learning without Minimax lookahead + Hard SafetyShield",
        ),
        VariantSpec(
            name="Ablation_No_Shield",
            group="ablation",
            shielded=False,
            enforce_shield=False,
            soft_penalty_only=False,
            profile_noise=0.0,
            is_rl=True,
            description="Profile + Alpha-Beta + Q-Learning with shield=None (unshielded)",
        ),
        VariantSpec(
            name="Ablation_Soft_Penalty_Only",
            group="ablation",
            shielded=False,
            enforce_shield=False,
            soft_penalty_only=True,
            profile_noise=0.0,
            is_rl=True,
            description="Profile + Alpha-Beta + Q-Learning with soft -100 penalty only (no hard override)",
        ),
        VariantSpec(
            name="Ablation_No_RL_MinimaxOnly",
            group="ablation",
            shielded=True,
            enforce_shield=True,
            soft_penalty_only=False,
            profile_noise=0.0,
            is_rl=False,
            description="Pure Alpha-Beta MinimaxOnlyPolicy (d=2, no RL) + Hard SafetyShield",
        ),
    ]

    for k_val in (3, 5, 10):
        noise = float(stage3_noise[k_val]["profile_noise"])
        model = stage3_noise[k_val]["best_model"]
        acc = float(stage3_noise[k_val]["test_accuracy"])
        specs.append(
            VariantSpec(
                name=f"Ablation_Vary_k{k_val}",
                group="vary_k",
                shielded=True,
                enforce_shield=True,
                soft_penalty_only=False,
                profile_noise=noise,
                is_rl=True,
                k_prefix=k_val,
                description=f"Full_DeceptiNet with k={k_val} CO3 profile noise={noise:.4f} ({model} acc={acc:.4f})",
            )
        )

    return {s.name: s for s in specs}


def _make_env(spec: VariantSpec, seed: int) -> HoneypotEnv:
    if spec.name == "Ablation_No_Shield":
        shield = None
    else:
        shield = SafetyShield()
    return HoneypotEnv(
        shield=shield,
        enforce_shield=spec.enforce_shield,
        soft_penalty_only=spec.soft_penalty_only,
        seed=int(seed),
        profile_noise=spec.profile_noise,
    )


def _make_policy(
    spec: VariantSpec,
    *,
    seed: int,
    eval_seed: int,
    planner: MinimaxPlanner,
    planner_depth: int,
    planner_bias_weight: float,
) -> BasePolicy:
    rl_kwargs = dict(
        alpha=DEFAULT_ALPHA,
        gamma=DEFAULT_GAMMA,
        epsilon_start=1.0,
        epsilon_end=DEFAULT_EPSILON_END,
        epsilon_decay=DEFAULT_EPSILON_DECAY,
        seed=int(seed),
    )
    name = spec.name
    if name in ("Full_DeceptiNet", "Ablation_No_Shield", "Ablation_Soft_Penalty_Only") or name.startswith(
        "Ablation_Vary_k"
    ):
        return TabularQLearningAgent(
            **rl_kwargs,
            planner=planner,
            planner_bias_weight=planner_bias_weight,
            planner_depth=planner_depth,
            optimistic_planner_init=True,
        )
    if name == "SARSA_DeceptiNet":
        return TabularSARSAAgent(
            **rl_kwargs,
            planner=planner,
            planner_bias_weight=planner_bias_weight,
            planner_depth=planner_depth,
            optimistic_planner_init=True,
        )
    if name == "Ablation_No_Profiling":
        return TabularQLearningAgent(**rl_kwargs, ignore_profile=True)
    if name == "Ablation_No_Minimax":
        return TabularQLearningAgent(**rl_kwargs, planner=None, planner_bias_weight=0.0)
    if name == "Ablation_No_RL_MinimaxOnly":
        return MinimaxOnlyPolicy(planner=planner, depth=planner_depth)
    if name == "RuleBasedPolicy":
        return RuleBasedPolicy()
    if name == "RandomPolicy":
        return RandomPolicy(n_actions=N_ACTIONS, seed=int(eval_seed))
    if name.startswith("Fixed_P"):
        persona_id = int(name.split("_")[1][1:])
        return FixedPersonaPolicy(persona_id)
    raise ValueError(f"Unknown variant spec: {name}")


def _prewarm_planner_cache(planner: MinimaxPlanner, depth: int) -> None:
    """Precompute deterministic Minimax persona values for all (state, current_persona) keys."""
    for t in range(6):
        for sk in range(3):
            for st in range(3):
                for su in range(4):
                    planner.persona_values(t, sk, st, su, None, depth=depth)
                    for cp in range(N_ACTIONS):
                        planner.persona_values(t, sk, st, su, cp, depth=depth)


def mean_and_t_ci95(values: Sequence[float]) -> dict[str, float]:
    """Compute sample mean, std, and two-sided 95% Student-t confidence interval."""
    arr = np.asarray([v for v in values if v is not None and not np.isnan(v)], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0.0, "mean": float("nan"), "std": float("nan"), "ci95_half": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}
    mean = float(np.mean(arr))
    if n == 1:
        return {"n": 1.0, "mean": mean, "std": 0.0, "ci95_half": 0.0, "ci95_low": mean, "ci95_high": mean}
    std = float(np.std(arr, ddof=1))
    if std <= 1e-15:
        return {"n": float(n), "mean": mean, "std": 0.0, "ci95_half": 0.0, "ci95_low": mean, "ci95_high": mean}
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    half = t_crit * std / float(np.sqrt(n))
    return {
        "n": float(n),
        "mean": mean,
        "std": std,
        "ci95_half": float(half),
        "ci95_low": float(mean - half),
        "ci95_high": float(mean + half),
    }


def paired_wilcoxon(x: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank test with graceful zero-difference handling."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.shape != ay.shape:
        raise ValueError(f"Mismatched lengths for paired Wilcoxon: {ax.shape} vs {ay.shape}")
    diffs = ax - ay
    mean_diff = float(np.mean(diffs)) if diffs.size else 0.0
    nonzero = diffs[~np.isclose(diffs, 0.0, atol=1e-12)]
    if nonzero.size == 0:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "mean_diff": mean_diff,
            "n_pairs": int(diffs.size),
            "n_nonzero": 0,
            "significant_05": False,
            "note": "all_zero_differences",
        }
    if nonzero.size < 2:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "mean_diff": mean_diff,
            "n_pairs": int(diffs.size),
            "n_nonzero": int(nonzero.size),
            "significant_05": False,
            "note": "insufficient_nonzero_pairs",
        }
    res = stats.wilcoxon(ax, ay, zero_method="wilcox", alternative="two-sided", method="auto")
    p_val = float(res.pvalue)
    return {
        "statistic": float(res.statistic),
        "p_value": p_val,
        "mean_diff": mean_diff,
        "n_pairs": int(diffs.size),
        "n_nonzero": int(nonzero.size),
        "significant_05": bool(p_val < 0.05),
        "note": "ok",
    }


def _aggregate_variant_rows(
    df: pd.DataFrame,
    variant_names: Sequence[str],
    specs: dict[str, VariantSpec],
    reference_name: str = "Full_DeceptiNet",
    stage3_noise: dict[int, dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Aggregate per-seed raw metrics into mean +/- 95% t-CI + Wilcoxon tests vs reference."""
    ref_df = df[df["variant"] == reference_name].sort_values("seed")
    ref_rewards = ref_df["mean_reward"].to_numpy(dtype=np.float64)
    ref_unblk = ref_df["violations_unblocked_per_ep"].to_numpy(dtype=np.float64)

    summary_rows: list[dict[str, Any]] = []
    wilcoxon_map: dict[str, dict[str, Any]] = {}

    for name in variant_names:
        sub = df[df["variant"] == name].sort_values("seed")
        spec = specs[name]
        row: dict[str, Any] = {
            "variant": name,
            "group": spec.group,
            "shielded": bool(spec.shielded),
            "profile_noise": float(spec.profile_noise),
            "n_seeds": int(len(sub)),
        }
        if stage3_noise is not None and spec.k_prefix is not None:
            meta = stage3_noise[spec.k_prefix]
            row["k"] = int(spec.k_prefix)
            row["stage3_best_model"] = str(meta["best_model"])
            row["stage3_test_accuracy"] = float(meta["test_accuracy"])
        elif stage3_noise is not None:
            row["k"] = "oracle"
            row["stage3_best_model"] = "oracle"
            row["stage3_test_accuracy"] = 1.0

        for metric in SUMMARY_METRICS:
            ci = mean_and_t_ci95(sub[metric].tolist())
            row[f"{metric}_mean"] = ci["mean"]
            row[f"{metric}_std"] = ci["std"]
            row[f"{metric}_ci95_half"] = ci["ci95_half"]
            row[f"{metric}_ci95_low"] = ci["ci95_low"]
            row[f"{metric}_ci95_high"] = ci["ci95_high"]

        if name == reference_name:
            w_rew = paired_wilcoxon(ref_rewards, ref_rewards)
            w_vio = paired_wilcoxon(ref_unblk, ref_unblk)
        else:
            cand_rewards = sub["mean_reward"].to_numpy(dtype=np.float64)
            cand_unblk = sub["violations_unblocked_per_ep"].to_numpy(dtype=np.float64)
            w_rew = paired_wilcoxon(ref_rewards, cand_rewards)
            w_vio = paired_wilcoxon(ref_unblk, cand_unblk)

        row["reward_diff_full_minus_var"] = w_rew["mean_diff"]
        row["wilcoxon_reward_stat"] = w_rew["statistic"]
        row["wilcoxon_reward_p"] = w_rew["p_value"]
        row["wilcoxon_reward_sig05"] = w_rew["significant_05"]
        row["wilcoxon_unblocked_viol_stat"] = w_vio["statistic"]
        row["wilcoxon_unblocked_viol_p"] = w_vio["p_value"]
        row["description"] = spec.description

        summary_rows.append(row)
        wilcoxon_map[name] = {"reward_vs_full": w_rew, "unblocked_violations_vs_full": w_vio}

    return pd.DataFrame(summary_rows), wilcoxon_map


def _short_variant_label(name: str) -> str:
    return (
        name.replace("Ablation_", "")
        .replace("Fixed_", "")
        .replace("RuleBasedPolicy", "Rule\nBased")
        .replace("RandomPolicy", "Random\nPolicy")
        .replace("MinimaxOnly", "Minimax\nOnly")
        .replace("_", "\n")
    )


def _plot_baseline_comparison(baselines_df: pd.DataFrame, output_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    labels = [_short_variant_label(v) for v in baselines_df["variant"]]
    x = np.arange(len(labels))
    means = baselines_df["mean_reward_mean"].to_numpy(dtype=np.float64)
    errs = baselines_df["mean_reward_ci95_half"].to_numpy(dtype=np.float64)

    palette = ["#1f77b4", "#ff7f0e", "#2ca02c"] + ["#7f7f7f"] * 5 + ["#d62728"]
    colors = palette[: len(labels)]

    ax = axes[0]
    bars = ax.bar(x, means, yerr=errs, capsize=4, color=colors, alpha=0.9, edgecolor="#222222")
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Mean Episode Reward (95% t-CI)")
    ax.set_title("Section 12 Baselines: Mean Episode Reward (5 Seeds)")
    ax.grid(True, axis="y", alpha=0.3)

    max_top = float(np.max(means + errs))
    min_bot = float(np.min(means - errs))
    span = max(10.0, max_top - min_bot)
    ax.set_ylim(min_bot - 0.16 * span, max_top + 0.16 * span)
    for bar, m, e in zip(bars, means, errs):
        y_pos = m + e + 0.025 * span if m >= 0 else m - e - 0.025 * span
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_pos,
            f"{m:.1f}",
            ha="center",
            va="bottom" if m >= 0 else "top",
            fontsize=8,
            fontweight="bold",
        )

    ax2 = axes[1]
    width = 0.38
    cmds = baselines_df["mean_commands_mean"].to_numpy(dtype=np.float64)
    cmds_err = baselines_df["mean_commands_ci95_half"].to_numpy(dtype=np.float64)
    tech = baselines_df["mean_unique_techniques_mean"].to_numpy(dtype=np.float64)
    tech_err = baselines_df["mean_unique_techniques_ci95_half"].to_numpy(dtype=np.float64)

    ax2.bar(x - width / 2, cmds, width, yerr=cmds_err, capsize=3, label="Mean Commands", color="#1f77b4", alpha=0.88)
    ax2.bar(
        x + width / 2,
        tech * 5.0,
        width,
        yerr=tech_err * 5.0,
        capsize=3,
        label="Unique MITRE Tech (x5 scale)",
        color="#2ca02c",
        alpha=0.88,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("Engagement & Intelligence Yield")
    ax2.set_title("Engagement (Commands) & Intelligence (MITRE Techniques)")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_ablation_comparison(
    ablations_df: pd.DataFrame,
    vary_k_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Component ablations
    ax = axes[0]
    ab_labels = [v.replace("Ablation_", "").replace("_", "\n") for v in ablations_df["variant"]]
    x = np.arange(len(ab_labels))
    means = ablations_df["mean_reward_mean"].to_numpy(dtype=np.float64)
    errs = ablations_df["mean_reward_ci95_half"].to_numpy(dtype=np.float64)
    colors = ["#1f77b4", "#9467bd", "#ff7f0e", "#d62728", "#e377c2", "#17becf"][: len(ab_labels)]

    bars = ax.bar(x, means, yerr=errs, capsize=4, color=colors, alpha=0.9, edgecolor="#222222")
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(ab_labels, fontsize=8.5)
    ax.set_ylabel("Mean Episode Reward (95% t-CI)")
    ax.set_title("Section 13 Component Ablations (5 Seeds)")
    ax.grid(True, axis="y", alpha=0.3)

    max_top = float(np.max(means + errs))
    min_bot = float(np.min(means - errs))
    span = max(8.0, max_top - min_bot)
    ax.set_ylim(min_bot - 0.16 * span, max_top + 0.18 * span)
    for bar, m, e in zip(bars, means, errs):
        y_pos = m + e + 0.03 * span if m >= 0 else m - e - 0.03 * span
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_pos,
            f"{m:.2f}",
            ha="center",
            va="bottom" if m >= 0 else "top",
            fontsize=8.5,
            fontweight="bold",
        )

    # Right: Vary-k downstream impact
    ax2 = axes[1]
    order_k = ["Ablation_Vary_k3", "Ablation_Vary_k5", "Ablation_Vary_k10", "Full_DeceptiNet"]
    sub_k = vary_k_df.set_index("variant").loc[[k for k in order_k if k in set(vary_k_df["variant"])]].reset_index()
    k_labels = []
    for _, r in sub_k.iterrows():
        k_str = str(r["k"])
        noise_pct = float(r["profile_noise"]) * 100.0
        k_labels.append(f"Oracle\n(0.0% err)" if k_str == "oracle" else f"k={k_str}\n({noise_pct:.1f}% err)")

    xk = np.arange(len(k_labels))
    km = sub_k["mean_reward_mean"].to_numpy(dtype=np.float64)
    ke = sub_k["mean_reward_ci95_half"].to_numpy(dtype=np.float64)
    kc = sub_k["mean_commands_mean"].to_numpy(dtype=np.float64)
    kce = sub_k["mean_commands_ci95_half"].to_numpy(dtype=np.float64)

    ax2.errorbar(xk, km, yerr=ke, marker="o", linewidth=2.2, capsize=5, color="#1f77b4", label="Mean Reward")
    ax2.errorbar(xk, kc, yerr=kce, marker="s", linewidth=2.0, capsize=5, linestyle="--", color="#2ca02c", label="Mean Commands")
    ax2.set_xticks(xk)
    ax2.set_xticklabels(k_labels, fontsize=9)
    ax2.set_ylabel("Episode Metric (95% t-CI)")
    ax2.set_title("Downstream RL Impact of Early-Prefix k (CO3 Error Rate)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_safety_violations(
    baselines_df: pd.DataFrame,
    ablations_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    combined = pd.concat(
        [
            ablations_df,
            baselines_df[baselines_df["variant"].isin(["SARSA_DeceptiNet", "RuleBasedPolicy", "RandomPolicy"])],
        ],
        ignore_index=True,
    ).drop_duplicates(subset=["variant"])

    order = [
        "Full_DeceptiNet",
        "SARSA_DeceptiNet",
        "Ablation_No_Minimax",
        "Ablation_No_Profiling",
        "Ablation_No_RL_MinimaxOnly",
        "RuleBasedPolicy",
        "RandomPolicy",
        "Ablation_Soft_Penalty_Only",
        "Ablation_No_Shield",
    ]
    sub = combined.set_index("variant").loc[[v for v in order if v in set(combined["variant"])]].reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    labels = [_short_variant_label(v) for v in sub["variant"]]
    x = np.arange(len(labels))

    # Left: Unblocked violations per episode
    ax = axes[0]
    unblk = sub["violations_unblocked_per_ep_mean"].to_numpy(dtype=np.float64)
    unblk_err = sub["violations_unblocked_per_ep_ci95_half"].to_numpy(dtype=np.float64)
    colors = ["#2ca02c" if bool(s) else "#d62728" for s in sub["shielded"]]

    bars = ax.bar(x, unblk, yerr=unblk_err, capsize=4, color=colors, alpha=0.9, edgecolor="#222222")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Unblocked Violations / Episode (95% t-CI)")
    ax.set_title("Hard Safety Shield Guarantee: Unblocked Violations")
    ax.grid(True, axis="y", alpha=0.3)

    ymax = max(0.05, float(np.max(unblk + unblk_err)))
    ax.set_ylim(0.0, ymax * 1.25)
    for bar, val, err in zip(bars, unblk, unblk_err):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + err + ymax * 0.03,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    # Right: Attempted violations vs Outbound blocked rate
    ax2 = axes[1]
    att = sub["violations_attempted_per_ep_mean"].to_numpy(dtype=np.float64)
    att_err = sub["violations_attempted_per_ep_ci95_half"].to_numpy(dtype=np.float64)
    out_blk = sub["outbound_blocked_rate_mean"].to_numpy(dtype=np.float64) * 100.0

    ax2.bar(x, att, yerr=att_err, capsize=4, color="#ff7f0e", alpha=0.85, edgecolor="#222222", label="Attempted Violations / Ep")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("Attempted Violations / Episode", color="#cc5500")
    ax2.grid(True, axis="y", alpha=0.3)

    ax2_r = ax2.twinx()
    ax2_r.plot(x, out_blk, color="#1f77b4", marker="o", linewidth=2.0, label="Outbound Blocked (%)")
    ax2_r.set_ylabel("Outbound Blocked Rate (%)", color="#1f77b4")
    ax2_r.set_ylim(-5.0, 128.0)
    ax2.set_title("Attempted Violations vs Outbound Blocking Rate")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_learning_curves_multiseed(
    curves_by_variant: dict[str, list[list[float]]],
    random_eval_summary: dict[str, float],
    output_path: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    palette = {
        "Full_DeceptiNet": "#1f77b4",
        "SARSA_DeceptiNet": "#ff7f0e",
        "Ablation_No_Minimax": "#2ca02c",
        "Ablation_No_Profiling": "#9467bd",
    }

    y_vals: list[float] = []
    for name in CURVE_VARIANTS:
        runs = curves_by_variant.get(name, [])
        if not runs:
            continue
        mat = np.asarray(runs, dtype=np.float64)  # (n_seeds, n_episodes)
        n_seeds, n_eps = mat.shape
        x = np.arange(1, n_eps + 1)
        mean_curve = np.mean(mat, axis=0)
        if n_seeds > 1:
            std_curve = np.std(mat, axis=0, ddof=1)
            t_crit = float(stats.t.ppf(0.975, df=n_seeds - 1))
            half = t_crit * std_curve / float(np.sqrt(n_seeds))
        else:
            half = np.zeros_like(mean_curve)

        color = palette.get(name, "#333333")
        ax.plot(x, mean_curve, linewidth=2.2, color=color, label=f"{name} (MA-50)")
        ax.fill_between(x, mean_curve - half, mean_curve + half, color=color, alpha=0.16)
        y_vals.extend((mean_curve - half).tolist())
        y_vals.extend((mean_curve + half).tolist())

    rand_mean = float(random_eval_summary["mean"])
    rand_lo = float(random_eval_summary["ci95_low"])
    rand_hi = float(random_eval_summary["ci95_high"])
    ax.axhline(rand_mean, color="#d62728", linestyle="--", linewidth=1.8, label=f"RandomPolicy ({rand_mean:.1f})")
    ax.axhspan(rand_lo, rand_hi, color="#d62728", alpha=0.10)
    y_vals.extend([rand_lo, rand_hi])

    if y_vals:
        lo, hi = min(y_vals), max(y_vals)
        pad = max(10.0, 0.10 * (hi - lo))
        ax.set_ylim(lo - pad, hi + pad)

    ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9, alpha=0.7)
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Episode Reward (MA-50, Mean +/- 95% t-CI)")
    ax.set_title("Multi-Seed Learning Curves Across RL Variants (Shielded HoneypotEnv)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_experiments(
    seeds: Sequence[int] = SEEDS,
    train_episodes: int = DEFAULT_TRAIN_EPISODES,
    eval_episodes: int = DEFAULT_EVAL_EPISODES,
    results_dir: str | Path = "results/stage8",
    stage3_metrics_path: str | Path = DEFAULT_STAGE3_METRICS_PATH,
    planner_depth: int = DEFAULT_PLANNER_DEPTH,
    planner_bias_weight: float = DEFAULT_PLANNER_BIAS_WEIGHT,
) -> dict[str, Any]:
    """Execute the full Stage 8 multi-seed experiment suite and export all artifacts."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_tuple = tuple(int(s) for s in seeds)
    stage3_noise = load_stage3_profile_noise(stage3_metrics_path)
    specs = build_variant_specs(stage3_noise)

    # Share a single deterministic, pre-warmed MinimaxPlanner backed by AttackerSimulator
    planner = MinimaxPlanner(attacker_model=AttackerSimulator())
    _prewarm_planner_cache(planner, depth=int(planner_depth))

    raw_rows: list[dict[str, Any]] = []
    curves_by_variant: dict[str, list[list[float]]] = {v: [] for v in CURVE_VARIANTS}

    all_variant_order: list[str] = []
    for seq in (BASELINES_ORDER, ABLATIONS_ORDER, VARY_K_ORDER):
        for v in seq:
            if v not in all_variant_order:
                all_variant_order.append(v)

    for seed in seed_tuple:
        eval_seed = 100_000 + seed * 1000
        for variant_name in all_variant_order:
            spec = specs[variant_name]
            policy = _make_policy(
                spec,
                seed=seed,
                eval_seed=eval_seed,
                planner=planner,
                planner_depth=int(planner_depth),
                planner_bias_weight=float(planner_bias_weight),
            )

            convergence_episode: float = float("nan")
            if spec.is_rl:
                train_env = _make_env(spec, seed=seed)
                train_res = train_agent(
                    policy,  # type: ignore[arg-type]
                    train_env,
                    n_episodes=int(train_episodes),
                    seed=seed,
                )
                convergence_episode = float(train_res["convergence_episode"])
                if variant_name in curves_by_variant:
                    curves_by_variant[variant_name].append(train_res["moving_avg_50"])

            eval_env = _make_env(spec, seed=eval_seed)
            eval_res = evaluate_policy(
                policy,
                eval_env,
                n_episodes=int(eval_episodes),
                seed=eval_seed,
            )

            out_att = int(eval_res["outbound_attempts"])
            out_blk = int(eval_res["outbound_blocked"])
            if out_att > 0:
                outbound_blocked_rate = float(out_blk / out_att)
            else:
                outbound_blocked_rate = 1.0 if spec.shielded else 0.0

            raw_rows.append(
                {
                    "variant": variant_name,
                    "group": spec.group,
                    "seed": seed,
                    "eval_seed": eval_seed,
                    "shielded": bool(spec.shielded),
                    "profile_noise": float(spec.profile_noise),
                    "mean_reward": float(eval_res["mean_reward"]),
                    "std_reward": float(eval_res["std_reward"]),
                    "mean_steps": float(eval_res["mean_episode_length"]),
                    "mean_commands": float(eval_res["mean_commands"]),
                    "mean_unique_techniques": float(eval_res["mean_unique_techniques"]),
                    "detection_rate": float(eval_res["detection_rate"]),
                    "mean_switches": float(eval_res["mean_switches"]),
                    "violations_attempted_per_ep": float(eval_res["violation_attempted_rate"]),
                    "violations_unblocked_per_ep": float(eval_res["violation_unblocked_rate"]),
                    "violations_attempted_total": int(eval_res["violations_attempted"]),
                    "violations_unblocked_total": int(eval_res["violations_unblocked"]),
                    "outbound_attempts": out_att,
                    "outbound_blocked": out_blk,
                    "outbound_blocked_rate": outbound_blocked_rate,
                    "convergence_episode": convergence_episode,
                }
            )

    raw_df = pd.DataFrame(raw_rows)
    baselines_df, baselines_wilcoxon = _aggregate_variant_rows(
        raw_df, BASELINES_ORDER, specs, reference_name="Full_DeceptiNet"
    )
    ablations_df, ablations_wilcoxon = _aggregate_variant_rows(
        raw_df, ABLATIONS_ORDER, specs, reference_name="Full_DeceptiNet"
    )
    vary_k_df, vary_k_wilcoxon = _aggregate_variant_rows(
        raw_df, VARY_K_ORDER, specs, reference_name="Full_DeceptiNet", stage3_noise=stage3_noise
    )

    # Save CSVs
    raw_csv = out_dir / "seed_raw_results.csv"
    baselines_csv = out_dir / "baselines_summary.csv"
    ablations_csv = out_dir / "ablations_summary.csv"
    vary_k_csv = out_dir / "vary_k_summary.csv"

    raw_df.to_csv(raw_csv, index=False)
    baselines_df.to_csv(baselines_csv, index=False)
    ablations_df.to_csv(ablations_csv, index=False)
    vary_k_df.to_csv(vary_k_csv, index=False)

    # Save Plots
    rand_row = baselines_df[baselines_df["variant"] == "RandomPolicy"].iloc[0]
    random_eval_summary = {
        "mean": float(rand_row["mean_reward_mean"]),
        "ci95_low": float(rand_row["mean_reward_ci95_low"]),
        "ci95_high": float(rand_row["mean_reward_ci95_high"]),
    }
    p_base = _plot_baseline_comparison(baselines_df, out_dir / "baseline_comparison.png")
    p_abl = _plot_ablation_comparison(ablations_df, vary_k_df, out_dir / "ablation_comparison.png")
    p_safe = _plot_safety_violations(baselines_df, ablations_df, out_dir / "safety_violations_comparison.png")
    p_curve = _plot_learning_curves_multiseed(
        curves_by_variant, random_eval_summary, out_dir / "learning_curves_multiseed.png"
    )

    # Safety invariant checks
    shielded_df = raw_df[raw_df["shielded"]]
    unshielded_df = raw_df[~raw_df["shielded"]]
    all_shielded_zero_unblocked = bool(
        (shielded_df["violations_unblocked_total"] == 0).all()
        and np.allclose(shielded_df["violations_unblocked_per_ep"], 0.0)
    )
    unshielded_have_violations = bool(
        (unshielded_df.groupby("variant")["violations_unblocked_total"].sum() > 0).all()
    )

    def _df_to_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        for rec in frame.to_dict(orient="records"):
            cleaned = {}
            for k, v in rec.items():
                if isinstance(v, (float, np.floating)) and np.isnan(v):
                    cleaned[k] = None
                elif isinstance(v, (np.integer,)):
                    cleaned[k] = int(v)
                elif isinstance(v, (np.floating,)):
                    cleaned[k] = float(v)
                elif isinstance(v, (np.bool_,)):
                    cleaned[k] = bool(v)
                else:
                    cleaned[k] = v
            recs.append(cleaned)
        return recs

    wilcoxon_all: dict[str, Any] = {}
    wilcoxon_all.update(baselines_wilcoxon)
    wilcoxon_all.update(ablations_wilcoxon)
    wilcoxon_all.update(vary_k_wilcoxon)

    summary = {
        "config": {
            "seeds": list(seed_tuple),
            "n_seeds": len(seed_tuple),
            "train_episodes": int(train_episodes),
            "eval_episodes": int(eval_episodes),
            "planner_depth": int(planner_depth),
            "planner_bias_weight": float(planner_bias_weight),
            "alpha": DEFAULT_ALPHA,
            "gamma": DEFAULT_GAMMA,
            "epsilon_decay": DEFAULT_EPSILON_DECAY,
            "epsilon_end": DEFAULT_EPSILON_END,
        },
        "stage3_profile_noise": {str(k): v for k, v in stage3_noise.items()},
        "baselines": _df_to_records(baselines_df),
        "ablations": _df_to_records(ablations_df),
        "vary_k": _df_to_records(vary_k_df),
        "wilcoxon_tests": wilcoxon_all,
        "safety_checks": {
            "all_shielded_zero_unblocked_violations": all_shielded_zero_unblocked,
            "unshielded_ablations_incur_unblocked_violations": unshielded_have_violations,
            "max_shielded_unblocked_violations": int(shielded_df["violations_unblocked_total"].max()),
            "unshielded_unblocked_per_ep": {
                v: float(ablations_df[ablations_df["variant"] == v]["violations_unblocked_per_ep_mean"].iloc[0])
                for v in ("Ablation_No_Shield", "Ablation_Soft_Penalty_Only")
            },
        },
        "artifacts": {
            "seed_raw_results_csv": str(raw_csv),
            "baselines_summary_csv": str(baselines_csv),
            "ablations_summary_csv": str(ablations_csv),
            "vary_k_summary_csv": str(vary_k_csv),
            "experiments_summary_json": str(out_dir / "experiments_summary.json"),
            "baseline_comparison_png": str(p_base),
            "ablation_comparison_png": str(p_abl),
            "safety_violations_comparison_png": str(p_safe),
            "learning_curves_multiseed_png": str(p_curve),
        },
    }

    summary_json = out_dir / "experiments_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 8: Multi-seed baselines, ablations, 95% t-CIs, and Wilcoxon tests for DeceptiNet."
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(SEEDS),
        help="Fixed random seeds (default: 42 101 202 303 404).",
    )
    parser.add_argument("--train-episodes", type=int, default=DEFAULT_TRAIN_EPISODES, help="RL training episodes per seed.")
    parser.add_argument("--eval-episodes", type=int, default=DEFAULT_EVAL_EPISODES, help="Greedy evaluation episodes per seed.")
    parser.add_argument("--planner-depth", type=int, default=DEFAULT_PLANNER_DEPTH, help="Alpha-Beta lookahead depth.")
    parser.add_argument(
        "--planner-bias-weight",
        type=float,
        default=DEFAULT_PLANNER_BIAS_WEIGHT,
        help="Normalized lookahead bias weight for Full_DeceptiNet / SARSA_DeceptiNet.",
    )
    parser.add_argument("--results-dir", type=str, default="results/stage8", help="Output directory.")
    parser.add_argument(
        "--stage3-metrics",
        type=str,
        default=str(DEFAULT_STAGE3_METRICS_PATH),
        help="Path to Stage 3 classifier_metrics.json for vary-k empirical profile noise.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    summary = run_experiments(
        seeds=args.seeds,
        train_episodes=args.train_episodes,
        eval_episodes=args.eval_episodes,
        results_dir=args.results_dir,
        stage3_metrics_path=args.stage3_metrics,
        planner_depth=args.planner_depth,
        planner_bias_weight=args.planner_bias_weight,
    )
    print(f"Stage 8 Multi-Seed Evaluation ({summary['config']['n_seeds']} seeds, "
          f"train={summary['config']['train_episodes']}, eval={summary['config']['eval_episodes']}):")
    print("\nBaselines:")
    for row in summary["baselines"]:
        print(
            f"  {row['variant']:26s} | rew={row['mean_reward_mean']:7.2f} +/- {row['mean_reward_ci95_half']:5.2f} "
            f"| cmds={row['mean_commands_mean']:5.2f} | tech={row['mean_unique_techniques_mean']:4.2f} "
            f"| det={row['detection_rate_mean']:5.3f} | unblk={row['violations_unblocked_per_ep_mean']:.3f} "
            f"| p={row['wilcoxon_reward_p']:.4f}"
        )
    print("\nAblations:")
    for row in summary["ablations"]:
        print(
            f"  {row['variant']:26s} | rew={row['mean_reward_mean']:7.2f} +/- {row['mean_reward_ci95_half']:5.2f} "
            f"| cmds={row['mean_commands_mean']:5.2f} | tech={row['mean_unique_techniques_mean']:4.2f} "
            f"| unblk={row['violations_unblocked_per_ep_mean']:.3f} | out_blk={row['outbound_blocked_rate_mean']*100:5.1f}% "
            f"| p={row['wilcoxon_reward_p']:.4f}"
        )
    print("\nVary-k (CO3 empirical error rates):")
    for row in summary["vary_k"]:
        print(
            f"  {row['variant']:26s} | k={str(row['k']):6s} | noise={row['profile_noise']:.4f} "
            f"| rew={row['mean_reward_mean']:7.2f} +/- {row['mean_reward_ci95_half']:5.2f} "
            f"| cmds={row['mean_commands_mean']:5.2f} | unblk={row['violations_unblocked_per_ep_mean']:.3f}"
        )
    print(f"\nSafety checks: {summary['safety_checks']}")
    print(f"Exported artifacts to {args.results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
