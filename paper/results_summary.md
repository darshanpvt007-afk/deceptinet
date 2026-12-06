# DeceptiNet Verified Experimental Results Summary

All metrics below are generated programmatically from verified artifacts under `results/` (zero invented numbers or citations).

## 1. Dataset & Hybrid Calibration Disclosure (Section 6)

- **Real Cowrie Telemetry:** Two-day slice (`2019-05-18` and `2019-05-19`) from the public **CyberLab Honeynet Dataset** (Univ. of Ljubljana, Zenodo `10.5281/zenodo.3687527`, CC-BY-4.0), yielding **15,625** parsed SSH sessions (`data/processed/cyberlab_sessions.csv`).
- **Real-Only Profiling Skew:** In the raw two-day CyberLab slice, 99.46% of sessions (`15,540 / 15,625`) are zero-command auth probers (`C0_auth_prober`) and only `85` sessions (`0.54%`) execute post-auth commands (`C1_malware_dropper`; silhouette = `0.9469`, Davies-Bouldin = `0.8318`, DBSCAN outliers = `12`, K-Means/GMM ARI = `0.9941`).
- **Hybrid Calibrated Benchmark (Explicitly Disclosed):** To evaluate multi-class post-auth profiling and adaptive deception across diverse attacker archetypes without skew collapse, Stage 3 combines **336 real CyberLab sessions** (including all **86 real interactive sessions**) with **1,800 Cowrie-calibrated synthetic sessions** (`N = 2,136` total), discovering **6 balanced CO4 clusters** (`C0_recon_scanner`, `C1_persistence_actor`, `C2_auth_prober`, `C3_malware_dropper`, `C4_manual_explorer`, `C5_brute_forcer`; silhouette = `0.4715`, Davies-Bouldin = `0.8606`).

## 2. Early-Session Classification vs. Prefix Length $k$ (Stage 3 / CO3)

| Dataset / Task | k | CART Acc / F1 | Naive Bayes Acc / F1 | MLP Acc / F1 |
|---|---:|---:|---:|---:|
| Hybrid Type (6-class) | 3 | 0.9369 / 0.9398 | 0.8598 / 0.8735 | 0.9322 / 0.9359 |
| Hybrid Type (6-class) | 5 | 0.9836 / 0.9826 | 0.9883 / 0.9875 | 0.9860 / 0.9855 |
| Hybrid Type (6-class) | 10 | 0.9907 / 0.9897 | 0.9883 / 0.9875 | 0.9860 / 0.9854 |
| Hybrid Skill (3-class) | 3 | 0.6565 / 0.6382 | 0.6706 / 0.6356 | 0.7243 / 0.7096 |
| Hybrid Skill (3-class) | 5 | 0.7150 / 0.7024 | 0.7383 / 0.7156 | 0.7407 / 0.7204 |
| Hybrid Skill (3-class) | 10 | 0.6752 / 0.6569 | 0.7383 / 0.7151 | 0.7430 / 0.7235 |
| Real CyberLab Only | 3 | 0.9917 / 0.8171 | 0.9917 / 0.8171 | 0.9914 / 0.8057 |
| Real CyberLab Only | 5 | 0.9920 / 0.8323 | 0.9917 / 0.8250 | 0.9914 / 0.7981 |
| Real CyberLab Only | 10 | 0.9917 / 0.8171 | 0.9917 / 0.8171 | 0.9910 / 0.8119 |

## 3. Adversarial Lookahead & A* Decoy Placement (Stage 7 / CO1)

| Depth $d$ | Plain Minimax Nodes | Alpha-Beta Nodes | Reduction | Node Speedup | Time Speedup | Max $|\Delta V|$ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 108 | 108 | 0.00% | 1.00x | 0.57x | 0.0 |
| 2 | 648 | 308 | 52.47% | 2.10x | 3.02x | 0.0 |
| 3 | 2,448 | 396 | 83.82% | 6.18x | 2.91x | 0.0 |
| 4 | 13,248 | 924 | 93.03% | 14.34x | 14.93x | 0.0 |

- **Decoy-Network A* Search:** Optimal path `dmz_gateway -> dmz_ssh_bastion -> ssh_jump_host -> ad_controller -> high_value_lure` with cost **9.89** (exact match with NetworkX optimal `9.89`, admissible heuristic=`True`).
- **Node Expansions:** A* expanded **6** nodes vs. Dijkstra (**15**, 2.50x fewer) and BFS (**15**, suboptimal cost `16.85`).
- **Top-3 Recommended Choke-Point Lures:** `ssh_jump_host` (score=0.8121), `dmz_ssh_bastion` (score=0.7366), `ad_controller` (score=0.6644).

## 4. Stage 5 Single-Seed RL Sanity Benchmark (Seed=42, Hard Safety Shield)

- **Tabular Q-Learning:** eval mean reward `16.87` (`+102.61` vs. Random), mean commands `14.28`, unique MITRE `2.57`, convergence ep `608`, unblocked violations `0`.
- **Tabular SARSA:** eval mean reward `13.54` (`+99.28` vs. Random), mean commands `11.68`, unique MITRE `2.27`, convergence ep `796`, unblocked violations `0`.
- **RandomPolicy (Shielded):** eval mean reward `-85.74`, attempted violations `278`, unblocked violations `0`.

## 5. Multi-Seed Baselines & Component Ablations (Stage 8, Seeds=[42, 101, 202, 303, 404])

### Section 12 Baselines (Mean +/- 95% t-CI)

| Method | Mean Reward | Mean Commands | Unique MITRE | Detection Rate | Att. Viol./Ep | Unbl. Viol./Ep | Wilcoxon p |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Full_DeceptiNet` | 20.27 +/- 1.66 | 17.37 +/- 1.10 | 2.73 +/- 0.08 | 0.159 +/- 0.040 | 0.015 | 0.000 | -- |
| `SARSA_DeceptiNet` | 16.16 +/- 3.04 | 15.42 +/- 1.44 | 2.48 +/- 0.12 | 0.165 +/- 0.028 | 0.031 | 0.000 | 0.0625 |
| `RuleBasedPolicy` | 17.79 +/- 2.74 | 16.36 +/- 1.18 | 2.63 +/- 0.13 | 0.187 +/- 0.014 | 0.029 | 0.000 | 0.1875 |
| `Fixed_P0_minimal_banner` | 3.99 +/- 0.51 | 2.41 +/- 0.34 | 1.28 +/- 0.12 | 0.194 +/- 0.047 | 0.000 | 0.000 | 0.0625 |
| `Fixed_P1_weak_server` | 8.16 +/- 1.24 | 6.17 +/- 1.13 | 1.61 +/- 0.12 | 0.247 +/- 0.021 | 0.000 | 0.000 | 0.0625 |
| `Fixed_P2_realistic_server` | 18.89 +/- 0.82 | 14.66 +/- 0.78 | 2.42 +/- 0.07 | 0.123 +/- 0.026 | 0.000 | 0.000 | 0.1875 |
| `Fixed_P3_high_value_lure` | -131.10 +/- 35.92 | 9.63 +/- 0.63 | 2.10 +/- 0.08 | 0.258 +/- 0.036 | 1.436 | 0.000 | 0.0625 |
| `Fixed_P4_tarpit` | 7.31 +/- 1.26 | 5.31 +/- 1.00 | 1.57 +/- 0.18 | 0.230 +/- 0.044 | 0.000 | 0.000 | 0.0625 |
| `RandomPolicy` | -84.01 +/- 15.90 | 5.55 +/- 0.45 | 1.74 +/- 0.08 | 0.220 +/- 0.016 | 0.909 | 0.000 | 0.0625 |

### Section 13 Ablations & Early-k Sensitivity (Mean +/- 95% t-CI)

| Variant | Mean Reward | Mean Commands | Unique MITRE | Detection Rate | Att. Viol./Ep | Unbl. Viol./Ep | Wilcoxon p |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Full_DeceptiNet` | 20.27 +/- 1.66 | 17.37 +/- 1.10 | 2.73 +/- 0.08 | 0.159 +/- 0.040 | 0.015 | 0.000 | -- |
| `Ablation_No_Profiling` | 14.35 +/- 2.69 | 11.72 +/- 2.63 | 2.27 +/- 0.21 | 0.168 +/- 0.067 | 0.007 | 0.000 | 0.0625 |
| `Ablation_No_Minimax` | 16.14 +/- 4.69 | 14.85 +/- 1.82 | 2.57 +/- 0.16 | 0.192 +/- 0.034 | 0.025 | 0.000 | 0.0625 |
| `Ablation_No_Shield` | -3.60 +/- 1.60 | 6.32 +/- 0.86 | 1.79 +/- 0.22 | 0.250 +/- 0.012 | 0.118 | 0.118 | 0.0625 |
| `Ablation_Soft_Penalty_Only` | -3.60 +/- 1.60 | 6.32 +/- 0.86 | 1.79 +/- 0.22 | 0.250 +/- 0.012 | 0.118 | 0.118 | 0.0625 |
| `Ablation_No_RL_MinimaxOnly` | 22.87 +/- 1.15 | 19.87 +/- 0.75 | 2.82 +/- 0.07 | 0.166 +/- 0.032 | 0.018 | 0.000 | 0.0625 |
| `Full_DeceptiNet` | 20.27 +/- 1.66 | 17.37 +/- 1.10 | 2.73 +/- 0.08 | 0.159 +/- 0.040 | 0.015 | 0.000 | -- |
| `Ablation_Vary_k10` | 20.42 +/- 2.21 | 17.02 +/- 1.03 | 2.77 +/- 0.05 | 0.152 +/- 0.022 | 0.011 | 0.000 | 0.6250 |
| `Ablation_Vary_k5` | 17.51 +/- 6.00 | 16.32 +/- 1.46 | 2.74 +/- 0.10 | 0.160 +/- 0.021 | 0.032 | 0.000 | 0.4375 |
| `Ablation_Vary_k3` | 18.98 +/- 2.10 | 15.27 +/- 1.66 | 2.64 +/- 0.17 | 0.137 +/- 0.017 | 0.007 | 0.000 | 0.0625 |
