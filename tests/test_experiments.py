"""Stage 8 tests for multi-seed baseline/ablation experiments, CIs, and Wilcoxon tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.experiments import (
    ABLATIONS_ORDER,
    BASELINES_ORDER,
    VARY_K_ORDER,
    load_stage3_profile_noise,
    mean_and_t_ci95,
    paired_wilcoxon,
    run_experiments,
)


def test_load_stage3_profile_noise(tmp_path: Path) -> None:
    noise = load_stage3_profile_noise("results/stage3/classifier_metrics.json")
    assert set(noise.keys()) == {3, 5, 10}
    for k in (3, 5, 10):
        assert 0.0 <= noise[k]["profile_noise"] <= 1.0
        assert noise[k]["profile_noise"] == pytest.approx(1.0 - noise[k]["test_accuracy"], abs=1e-6)
    assert noise[10]["test_accuracy"] >= noise[3]["test_accuracy"]

    # Fallback when file does not exist
    fb = load_stage3_profile_noise(tmp_path / "nonexistent.json")
    assert set(fb.keys()) == {3, 5, 10}


def test_stats_helpers_t_ci_and_wilcoxon() -> None:
    ci = mean_and_t_ci95([10.0, 12.0, 14.0, 16.0, 18.0])
    assert ci["mean"] == pytest.approx(14.0)
    assert ci["ci95_low"] < 14.0 < ci["ci95_high"]
    assert ci["ci95_half"] > 0.0

    # Zero-variance case produces zero CI width cleanly
    ci_zero = mean_and_t_ci95([5.0, 5.0, 5.0, 5.0, 5.0])
    assert ci_zero["mean"] == pytest.approx(5.0)
    assert ci_zero["ci95_half"] == 0.0

    # Single-sample case
    ci_one = mean_and_t_ci95([7.5])
    assert ci_one["mean"] == pytest.approx(7.5)
    assert ci_one["ci95_half"] == 0.0

    # Paired Wilcoxon: all-zero diffs handled gracefully
    w_zero = paired_wilcoxon([1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 2.0, 3.0, 4.0, 5.0])
    assert w_zero["p_value"] == 1.0
    assert w_zero["n_nonzero"] == 0
    assert w_zero["significant_05"] is False

    # Paired Wilcoxon: distinct 5-seed separation
    w_sep = paired_wilcoxon([20.0, 21.0, 19.5, 20.5, 22.0], [5.0, 6.0, 4.5, 5.5, 7.0])
    assert 0.0 <= w_sep["p_value"] <= 1.0
    assert w_sep["mean_diff"] == pytest.approx(15.0)
    assert w_sep["n_nonzero"] == 5


def test_run_experiments_2seed_smoke_and_artifacts(tmp_path: Path) -> None:
    summary = run_experiments(
        seeds=(42, 101),
        train_episodes=80,
        eval_episodes=40,
        results_dir=tmp_path,
    )

    # All required CSV, JSON, and PNG artifacts must exist and be non-empty
    expected_files = [
        "seed_raw_results.csv",
        "baselines_summary.csv",
        "ablations_summary.csv",
        "vary_k_summary.csv",
        "experiments_summary.json",
        "baseline_comparison.png",
        "ablation_comparison.png",
        "safety_violations_comparison.png",
        "learning_curves_multiseed.png",
    ]
    for fname in expected_files:
        fpath = tmp_path / fname
        assert fpath.exists(), f"Missing artifact: {fname}"
        assert fpath.stat().st_size > 100, f"Artifact unexpectedly small: {fname}"

    raw_df = pd.read_csv(tmp_path / "seed_raw_results.csv")
    baselines_df = pd.read_csv(tmp_path / "baselines_summary.csv")
    ablations_df = pd.read_csv(tmp_path / "ablations_summary.csv")
    vary_k_df = pd.read_csv(tmp_path / "vary_k_summary.csv")

    assert list(baselines_df["variant"]) == list(BASELINES_ORDER)
    assert list(ablations_df["variant"]) == list(ABLATIONS_ORDER)
    assert list(vary_k_df["variant"]) == list(VARY_K_ORDER)
    assert set(raw_df["seed"].unique()) == {42, 101}

    # Shielded methods MUST have strictly zero unblocked violations
    shielded_raw = raw_df[raw_df["shielded"]]
    assert (shielded_raw["violations_unblocked_total"] == 0).all()
    assert np.allclose(shielded_raw["violations_unblocked_per_ep"], 0.0)
    assert summary["safety_checks"]["all_shielded_zero_unblocked_violations"] is True

    # Unshielded ablations MUST incur unblocked violations (> 0)
    for unsh in ("Ablation_No_Shield", "Ablation_Soft_Penalty_Only"):
        sub = raw_df[raw_df["variant"] == unsh]
        assert int(sub["violations_unblocked_total"].sum()) > 0
    assert summary["safety_checks"]["unshielded_ablations_incur_unblocked_violations"] is True

    # Verify finite CIs and valid Wilcoxon p-values across summary tables
    for frame in (baselines_df, ablations_df, vary_k_df):
        assert np.all(np.isfinite(frame["mean_reward_mean"]))
        assert np.all(frame["mean_reward_ci95_low"] <= frame["mean_reward_mean"] + 1e-12)
        assert np.all(frame["mean_reward_mean"] <= frame["mean_reward_ci95_high"] + 1e-12)
        assert np.all((frame["wilcoxon_reward_p"] >= 0.0) & (frame["wilcoxon_reward_p"] <= 1.0))

    # Verify JSON loads cleanly and matches safety checks
    loaded = json.loads((tmp_path / "experiments_summary.json").read_text(encoding="utf-8"))
    assert loaded["config"]["seeds"] == [42, 101]
    assert loaded["safety_checks"]["all_shielded_zero_unblocked_violations"] is True
