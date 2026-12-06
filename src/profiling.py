"""Stage 2 (CO4): Unsupervised attacker profiling with PCA, K-Means, DBSCAN, and GMM.

Standardizes session features, runs PCA (reporting explained variance), sweeps K-Means
over candidate k values to choose k by silhouette score, flags outlier sessions with
DBSCAN, fits a Gaussian Mixture Model (EM) for comparison, and exports cluster profiles
and diagnostic plots.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/deceptinet_mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.features import PROFILING_FEATURE_COLUMNS, build_feature_matrix, extract_session_features


@dataclass
class KMeansSweepEntry:
    k: int
    inertia: float
    silhouette: float
    davies_bouldin: float


@dataclass
class ProfilingResult:
    n_sessions: int
    n_features: int
    seed: int
    pca_explained_variance_ratio: list[float]
    pca_cumulative_variance: list[float]
    pca_components_for_90pct: int
    kmeans_sweep: list[KMeansSweepEntry]
    best_k: int
    best_silhouette: float
    best_davies_bouldin: float
    dbscan_eps: float
    dbscan_min_samples: int
    dbscan_n_clusters: int
    dbscan_n_outliers: int
    dbscan_outlier_ratio: float
    gmm_silhouette: float
    gmm_davies_bouldin: float
    gmm_bic: float
    gmm_aic: float
    kmeans_gmm_ari: float
    cluster_names: dict[int, str]


def _describe_cluster(row: pd.Series, cluster_id: int) -> str:
    """Assign an interpretable data-driven descriptor from cluster centroid statistics."""
    login_attempts = float(row.get("num_login_attempts", 0.0))
    failed_ratio = float(row.get("failed_login_ratio", 0.0))
    num_cmds = float(row.get("num_commands", 0.0))
    mean_ic = float(row.get("mean_inter_command_sec", 0.0))
    dl_rate = float(row.get("has_download_cmd", 0.0))
    exec_rate = float(row.get("has_execute_cmd", 0.0))
    recon = float(row.get("cmd_recon_count", 0.0))
    persist = float(row.get("cmd_persistence_count", 0.0))
    outbound = float(row.get("num_outbound_requests", 0.0))

    if num_cmds < 0.5:
        if outbound >= 5.0:
            return f"C{cluster_id}_outbound_tunneler"
        if login_attempts >= 2.0 and failed_ratio >= 0.7:
            return f"C{cluster_id}_brute_forcer"
        if login_attempts == 0.0:
            return f"C{cluster_id}_port_scanner"
        return f"C{cluster_id}_auth_prober"

    if dl_rate >= 0.35 or (exec_rate >= 0.5 and dl_rate >= 0.1):
        return f"C{cluster_id}_malware_dropper"
    if mean_ic >= 2.5:
        return f"C{cluster_id}_manual_explorer"
    if persist >= 1.0:
        return f"C{cluster_id}_persistence_actor"
    if num_cmds >= 8.0:
        return f"C{cluster_id}_manual_explorer"
    if recon >= 1.0:
        return f"C{cluster_id}_recon_scanner"
    return f"C{cluster_id}_interactive_actor"


def _compute_silhouette(X: np.ndarray, labels: np.ndarray, seed: int, max_sample: int = 5000) -> float:
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(unique_labels) >= len(X):
        return float("nan")
    sample_size = min(len(X), max_sample) if len(X) > max_sample else None
    return float(silhouette_score(X, labels, sample_size=sample_size, random_state=seed))


def _compute_dbi(X: np.ndarray, labels: np.ndarray) -> float:
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(unique_labels) >= len(X):
        return float("nan")
    return float(davies_bouldin_score(X, labels))


def run_profiling(
    sessions_or_features_df: pd.DataFrame,
    k_range: Sequence[int] = (2, 3, 4, 5, 6, 7, 8),
    seed: int = 42,
    dbscan_eps: float = 1.5,
    dbscan_min_samples: int = 10,
    feature_columns: Sequence[str] = PROFILING_FEATURE_COLUMNS,
) -> tuple[pd.DataFrame, pd.DataFrame, ProfilingResult, np.ndarray]:
    """Run Stage 2 CO4 profiling pipeline.

    Returns:
        labeled_df: Per-session DataFrame with features, PC1/PC2, cluster_id,
                    cluster_label, dbscan_label, is_outlier, and gmm_cluster.
        profile_df: Per-cluster summary statistics DataFrame.
        result: ProfilingResult metrics dataclass.
        X_pca: Full PCA projection array.
    """
    if all(col in sessions_or_features_df.columns for col in feature_columns):
        df = sessions_or_features_df.copy()
    else:
        df = extract_session_features(sessions_or_features_df)

    n_sessions = len(df)
    if n_sessions < 3:
        raise ValueError(f"Profiling requires at least 3 sessions, got {n_sessions}")

    X_raw, active_cols = build_feature_matrix(df, feature_columns=feature_columns, apply_log1p=True)

    # Drop zero-variance features before scaling so PCA/DBSCAN stay well-conditioned
    stds = np.std(X_raw, axis=0)
    non_const_mask = stds > 1e-12
    if not np.any(non_const_mask):
        raise ValueError("All profiling features have zero variance.")

    X_active = X_raw[:, non_const_mask]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_active)

    # PCA
    n_pca = min(X_scaled.shape[0], X_scaled.shape[1])
    pca = PCA(n_components=n_pca, random_state=seed)
    X_pca = pca.fit_transform(X_scaled)
    evr = [float(x) for x in pca.explained_variance_ratio_]
    cum_evr = [float(x) for x in np.cumsum(evr)]
    n_90 = int(np.searchsorted(cum_evr, 0.90) + 1)
    n_90 = min(n_90, n_pca)

    # Cluster in PCA subspace retaining >= 90% variance (at least 2 dims when available)
    cluster_dims = max(min(2, n_pca), min(n_90, 10))
    X_cluster = X_pca[:, :cluster_dims]

    # K-Means sweep
    valid_ks = [int(k) for k in k_range if 2 <= int(k) < n_sessions]
    if not valid_ks:
        valid_ks = [2]

    sweep: list[KMeansSweepEntry] = []
    models: dict[int, KMeans] = {}
    for k in valid_ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(X_cluster)
        sil = _compute_silhouette(X_cluster, labels, seed=seed)
        dbi = _compute_dbi(X_cluster, labels)
        sweep.append(
            KMeansSweepEntry(
                k=k,
                inertia=float(km.inertia_),
                silhouette=sil,
                davies_bouldin=dbi,
            )
        )
        models[k] = km

    # Pick k maximizing silhouette (deterministic tie-break: smaller k)
    best_entry = max(
        sweep,
        key=lambda e: (e.silhouette if not np.isnan(e.silhouette) else -1e9, -e.k),
    )
    best_k = best_entry.k
    best_km = models[best_k]
    kmeans_labels = best_km.labels_.astype(int)

    # DBSCAN outlier detection (scale min_samples gracefully on small datasets)
    eff_min_samples = min(dbscan_min_samples, max(2, n_sessions // 5))
    dbscan = DBSCAN(eps=dbscan_eps, min_samples=eff_min_samples)
    dbscan_labels = dbscan.fit_predict(X_cluster)
    n_outliers = int(np.sum(dbscan_labels == -1))
    dbscan_clusters = int(len(set(dbscan_labels) - {-1}))

    # GMM via EM comparison
    gmm = GaussianMixture(
        n_components=best_k,
        covariance_type="full",
        reg_covar=1e-5,
        n_init=3,
        random_state=seed,
    )
    gmm_labels = gmm.fit_predict(X_cluster).astype(int)
    gmm_sil = _compute_silhouette(X_cluster, gmm_labels, seed=seed)
    gmm_dbi = _compute_dbi(X_cluster, gmm_labels)
    ari = float(adjusted_rand_score(kmeans_labels, gmm_labels))

    df["pc1"] = X_pca[:, 0]
    df["pc2"] = X_pca[:, 1] if X_pca.shape[1] > 1 else 0.0
    df["cluster_id"] = kmeans_labels
    df["dbscan_label"] = dbscan_labels
    df["is_outlier"] = dbscan_labels == -1
    df["gmm_cluster"] = gmm_labels

    # Build interpretable cluster profile summary table
    summary_cols = [
        "num_login_attempts",
        "failed_login_ratio",
        "login_succeeded_int",
        "num_commands",
        "num_distinct_commands",
        "duration_sec",
        "mean_inter_command_sec",
        "cmd_recon_count",
        "cmd_download_count",
        "cmd_execute_count",
        "cmd_persistence_count",
        "cmd_cleanup_count",
        "has_download_cmd",
        "has_execute_cmd",
        "num_file_downloads",
        "num_outbound_requests",
        "is_ssh",
        "is_telnet",
    ]
    present_summary_cols = [c for c in summary_cols if c in df.columns]
    grouped = df.groupby("cluster_id")
    profile_df = grouped[present_summary_cols].mean().round(4)
    profile_df.insert(0, "session_count", grouped.size())
    profile_df.insert(1, "session_share", (grouped.size() / n_sessions).round(4))
    profile_df.insert(2, "outlier_rate", grouped["is_outlier"].mean().round(4))

    cluster_names: dict[int, str] = {}
    for cid, row in profile_df.iterrows():
        cluster_names[int(cid)] = _describe_cluster(row, int(cid))

    profile_df.insert(0, "cluster_label", [cluster_names[int(cid)] for cid in profile_df.index])
    profile_df = profile_df.reset_index()

    df["cluster_label"] = df["cluster_id"].map(cluster_names)

    result = ProfilingResult(
        n_sessions=n_sessions,
        n_features=int(np.sum(non_const_mask)),
        seed=seed,
        pca_explained_variance_ratio=evr,
        pca_cumulative_variance=cum_evr,
        pca_components_for_90pct=n_90,
        kmeans_sweep=sweep,
        best_k=best_k,
        best_silhouette=best_entry.silhouette,
        best_davies_bouldin=best_entry.davies_bouldin,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=eff_min_samples,
        dbscan_n_clusters=dbscan_clusters,
        dbscan_n_outliers=n_outliers,
        dbscan_outlier_ratio=round(n_outliers / n_sessions, 6),
        gmm_silhouette=gmm_sil,
        gmm_davies_bouldin=gmm_dbi,
        gmm_bic=float(gmm.bic(X_cluster)),
        gmm_aic=float(gmm.aic(X_cluster)),
        kmeans_gmm_ari=ari,
        cluster_names=cluster_names,
    )

    return df, profile_df, result, X_pca


def save_profiling_plots(
    labeled_df: pd.DataFrame,
    result: ProfilingResult,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Export Stage 2 diagnostic figures (silhouette sweep, PCA variance, PCA clusters)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Silhouette & Davies-Bouldin vs k
    ks = [e.k for e in result.kmeans_sweep]
    sils = [e.silhouette for e in result.kmeans_sweep]
    dbis = [e.davies_bouldin for e in result.kmeans_sweep]

    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    ax1.plot(ks, sils, marker="o", linewidth=2, color="#1f77b4", label="Silhouette (higher is better)")
    ax1.axvline(result.best_k, linestyle="--", color="#2ca02c", alpha=0.8, label=f"Selected k={result.best_k}")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Silhouette Score", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(ks, dbis, marker="s", linestyle=":", linewidth=2, color="#d62728", label="Davies-Bouldin (lower is better)")
    ax2.set_ylabel("Davies-Bouldin Index", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=8.5)
    ax1.set_title("K-Means Cluster Selection: Silhouette & Davies-Bouldin vs. k")
    fig.tight_layout()
    sil_path = out / "silhouette_vs_k.png"
    fig.savefig(sil_path, dpi=200)
    plt.close(fig)
    paths["silhouette_vs_k"] = sil_path

    # 2. PCA Explained Variance
    pcs = list(range(1, len(result.pca_explained_variance_ratio) + 1))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(pcs, result.pca_explained_variance_ratio, alpha=0.7, label="Individual variance")
    ax.plot(pcs, result.pca_cumulative_variance, marker="o", color="#d62728", linewidth=2, label="Cumulative variance")
    ax.axhline(0.90, linestyle="--", color="#555555", alpha=0.7, label="90% threshold")
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance Ratio")
    ax.set_title("PCA Explained Variance on Standardized Session Features")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    pca_var_path = out / "pca_explained_variance.png"
    fig.savefig(pca_var_path, dpi=200)
    plt.close(fig)
    paths["pca_explained_variance"] = pca_var_path

    # 3. PCA 2D Cluster Scatter + DBSCAN Outliers
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    # Subsample deterministically for clean rendering if very large
    plot_df = labeled_df
    if len(plot_df) > 6000:
        plot_df = plot_df.sample(n=6000, random_state=result.seed)

    inliers = plot_df[~plot_df["is_outlier"]]
    outliers = plot_df[plot_df["is_outlier"]]

    for cid, grp in inliers.groupby("cluster_id"):
        label = result.cluster_names.get(int(cid), f"Cluster {cid}")
        ax.scatter(grp["pc1"], grp["pc2"], s=14, alpha=0.55, label=f"{label} (n={int((labeled_df['cluster_id']==cid).sum())})")

    if not outliers.empty:
        ax.scatter(
            outliers["pc1"],
            outliers["pc2"],
            s=22,
            marker="x",
            color="black",
            alpha=0.7,
            label=f"DBSCAN outliers (total={result.dbscan_n_outliers})",
        )

    pc1_var = result.pca_explained_variance_ratio[0] * 100.0
    pc2_var = (result.pca_explained_variance_ratio[1] * 100.0) if len(result.pca_explained_variance_ratio) > 1 else 0.0
    ax.set_xlabel(f"PC1 ({pc1_var:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pc2_var:.1f}% variance)")
    ax.set_title(f"Attacker Behavior Profiles in PCA Space (K-Means k={result.best_k})")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8, markerscale=1.4)
    fig.tight_layout()
    pca_cluster_path = out / "pca_clusters.png"
    fig.savefig(pca_cluster_path, dpi=200)
    plt.close(fig)
    paths["pca_clusters"] = pca_cluster_path

    return paths


def save_profiling_artifacts(
    labeled_df: pd.DataFrame,
    profile_df: pd.DataFrame,
    result: ProfilingResult,
    processed_output: str | Path = "data/processed/sessions_profiled.csv",
    results_dir: str | Path = "results/stage2",
) -> dict[str, Path]:
    """Persist labeled sessions, cluster profile table, JSON metrics, and plots."""
    proc_path = Path(processed_output)
    proc_path.parent.mkdir(parents=True, exist_ok=True)
    labeled_df.to_csv(proc_path, index=False)

    res_dir = Path(results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)

    profiles_path = res_dir / "cluster_profiles.csv"
    profile_df.to_csv(profiles_path, index=False)

    metrics_path = res_dir / "profiling_metrics.json"
    metrics_dict = asdict(result)
    metrics_path.write_text(json.dumps(metrics_dict, indent=2), encoding="utf-8")

    plot_paths = save_profiling_plots(labeled_df, result, res_dir)
    return {
        "sessions_profiled": proc_path,
        "cluster_profiles": profiles_path,
        "profiling_metrics": metrics_path,
        **plot_paths,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2: PCA, K-Means, DBSCAN, and GMM profiling.")
    parser.add_argument("input_csv", help="Stage 1 sessions CSV or Stage 2 features CSV.")
    parser.add_argument("--k-min", type=int, default=2, help="Minimum K-Means k.")
    parser.add_argument("--k-max", type=int, default=8, help="Maximum K-Means k.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--dbscan-eps", type=float, default=1.5, help="DBSCAN eps in PCA space.")
    parser.add_argument("--dbscan-min-samples", type=int, default=10, help="DBSCAN min_samples.")
    parser.add_argument(
        "--output-sessions",
        default="data/processed/sessions_profiled.csv",
        help="Path to save profiled sessions CSV.",
    )
    parser.add_argument(
        "--results-dir",
        default="results/stage2",
        help="Directory for cluster profiles, metrics JSON, and plots.",
    )
    args = parser.parse_args(argv)

    df_in = pd.read_csv(args.input_csv)
    labeled_df, profile_df, result, _ = run_profiling(
        df_in,
        k_range=range(args.k_min, args.k_max + 1),
        seed=args.seed,
        dbscan_eps=args.dbscan_eps,
        dbscan_min_samples=args.dbscan_min_samples,
    )
    artifacts = save_profiling_artifacts(
        labeled_df,
        profile_df,
        result,
        processed_output=args.output_sessions,
        results_dir=args.results_dir,
    )
    print(
        f"Profiled {result.n_sessions} sessions ({result.n_features} active features) | "
        f"PCA 90% var in {result.pca_components_for_90pct} PCs | "
        f"Best K-Means k={result.best_k} (silhouette={result.best_silhouette:.4f}, DBI={result.best_davies_bouldin:.4f}) | "
        f"DBSCAN outliers={result.dbscan_n_outliers} ({result.dbscan_outlier_ratio*100:.2f}%) | "
        f"GMM sil={result.gmm_silhouette:.4f}, ARI={result.kmeans_gmm_ari:.4f}"
    )
    print("Saved artifacts:", {k: str(v) for k, v in artifacts.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
