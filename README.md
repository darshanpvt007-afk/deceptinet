# DeceptiNet

**DeceptiNet: A Neuro-Symbolic Reinforcement Learning Framework with Safety-Verified Persona Adaptation for Honeypot Deception**

> **Defensive research only.** This repository is built and evaluated strictly on public honeypot logs and an offline Gymnasium simulator. It contains no exploit code, malware, scanners, or live network/honeypot deployments. All experiments are CPU-only with fixed random seeds for end-to-end reproducibility.

---

## Overview & Neuro-Symbolic Architecture

DeceptiNet integrates four core AI pillars to adaptively select decoy honeypot personas (`P0`–`P4`) while guaranteeing hard safety invariants:

1. **Unsupervised Attacker Profiling (CO4, Stage 2):** Parses Cowrie SSH/Telnet JSON/JSONL logs into per-session behavioral features (with MITRE ATT&CK tactic tagging), standardizes and reduces dimensionality via PCA, and discovers attacker clusters via K-Means (silhouette-selected), DBSCAN outlier detection, and GMM validation.
2. **Early-Session Classification (CO3, Stage 3):** Predicts attacker type (`C0`–`C5`) and skill bucket (`low`, `medium`, `high`) from strictly leak-free first-$k$ command prefixes ($k \in \{3, 5, 10\}$) using CART, Naive Bayes, and MLP classifiers.
3. **Offline Deception Simulator (Stage 4):** `HoneypotEnv` (`gymnasium.Env`) with 6 cluster-calibrated Markov attacker models (`216` abstract states $\times$ `5` personas: `minimal_banner`, `weak_server`, `realistic_server`, `high_value_lure`, `tarpit`).
4. **Adversarial Lookahead Planning (CO1, Stage 7):** Formal PEAS specification, depth-limited Minimax with Alpha-Beta pruning over Defender/Attacker turns, and A* search over a 15-node simulated enterprise decoy network for choke-point lure placement.
5. **Persona Policy Learning (CO5, Stage 5):** Tabular Q-learning and SARSA with optional Alpha-Beta lookahead biasing/optimistic initialization and profile-ablation mode (`ignore_profile=True`).
6. **Symbolic Logic Safety Shield (CO2, Stage 6):** Plain-Python forward-chaining Horn-clause safety engine enforcing 5 hard invariants (`R1`–`R5`, guaranteeing **0.00 unblocked safety violations** and **100% outbound blocking**) plus an SLDNF-style backward-chaining prover (`explain_why`) explaining why any persona was blocked or chosen.
7. **Multi-Seed Experiments & Paper Artifacts (Stages 8–9):** 5-seed evaluation across all Section 12 baselines and Section 13 ablations with 95% Student-$t$ confidence intervals, paired Wilcoxon signed-rank tests, and reproducible IEEE-ready figures (300 DPI PNG + PDF) and booktabs LaTeX tables.

---

## Repository Structure

```text
deceptinet/
  data/
    dataset_search_report.md        # Stage 0: Verified public honeypot dataset survey
    raw/                            # Public CyberLab Cowrie .json.gz slices (git-ignored)
    processed/                      # Parsed session tables & profiled datasets
    sample/sample_cowrie.jsonl      # Deterministic sample Cowrie JSONL fixture for tests
  src/
    parse_logs.py                   # Stage 1: Cowrie JSON/JSONL(.gz) parser
    features.py                     # Stage 2: Per-session & leak-free first-k prefix features
    profiling.py                    # Stage 2 (CO4): PCA + K-Means + DBSCAN + GMM profiling
    classifier.py                   # Stage 3 (CO3): Hybrid calibration + early-k CART/NB/MLP
    attacker_sim.py                 # Stage 4: Calibrated Markov attacker models (C0..C5)
    env.py                          # Stage 4: HoneypotEnv (Gymnasium, 216 states, 5 personas)
    agent.py                        # Stage 5 (CO5): Tabular Q-learning, SARSA & baselines
    shield.py                       # Stage 6 (CO2): Forward/backward-chaining SafetyShield
    planner.py                      # Stage 7 (CO1): PEAS, Alpha-Beta Minimax & A* lure search
    experiments.py                  # Stage 8: 5-seed baselines, ablations, CIs & Wilcoxon tests
  tests/
    test_parse_logs.py              # Stage 1 tests
    test_features_and_profiling.py  # Stage 2 tests
    test_classifier.py              # Stage 3 tests
    test_env.py                     # Stage 4 tests (incl. Gymnasium check_env & 1,000-ep rollout)
    test_agent.py                   # Stage 5 tests
    test_shield.py                  # Stage 6 tests (all 5 rules + backward proofs)
    test_planner.py                 # Stage 7 tests (exact AB match, speedup > 1x, A* optimality)
    test_experiments.py             # Stage 8 tests (multi-seed pipeline, CIs, Wilcoxon, safety)
  results/
    stage2/                         # Real CyberLab profiling metrics & plots
    stage3/                         # Early-k classification metrics, CSVs & confusion matrices
    stage5/                         # Single-seed RL learning curves & metrics
    stage7/                         # Alpha-Beta speedup & A* decoy network outputs
    stage8/                         # 5-seed baseline/ablation CSVs, JSON & plots
  paper/
    build_paper_artifacts.py        # Stage 9: Reproducible IEEE figure & LaTeX table builder
    figures/                        # IEEE-ready 300 DPI PNG + vector PDF figures (fig1..fig6)
    tables/                         # LaTeX booktabs tables (table1..table7)
    results_summary.md              # Programmatically verified end-to-end results report
  pyproject.toml
  requirements.txt
```

---

## Setup & Reproduction Commands (Stages 1–9)

### Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run Full Test Suite (Stages 1–8)

```bash
.venv/bin/pytest -W error -v
```

### Reproduce All Stages End-to-End

```bash
# Stage 1: Parse Cowrie JSONL logs (sample fixture or CyberLab raw slices)
.venv/bin/python -m src.parse_logs data/sample/sample_cowrie.jsonl --output data/processed/sample_sessions.csv
.venv/bin/python -m src.parse_logs data/raw/cyberlab_2019-05-18.json.gz data/raw/cyberlab_2019-05-19.json.gz \
    --output data/processed/cyberlab_sessions.csv

# Stage 2 (CO4): Feature extraction + unsupervised PCA / K-Means / DBSCAN / GMM profiling
.venv/bin/python -m src.features data/processed/cyberlab_sessions.csv -o data/processed/session_features.csv
.venv/bin/python -m src.profiling data/processed/session_features.csv \
    --output-csv data/processed/sessions_profiled.csv --results-dir results/stage2 --seed 42

# Stage 3 (CO3): Early-session classification (CART, Naive Bayes, MLP) across k=3, 5, 10
.venv/bin/python -m src.classifier --sessions-csv data/processed/cyberlab_sessions.csv \
    --results-dir results/stage3 --seed 42

# Stage 4: HoneypotEnv 1,000-episode smoke benchmark
.venv/bin/python -m src.env --episodes 1000 --seed 42

# Stage 5 (CO5): Single-seed Q-learning & SARSA vs. Random baseline
.venv/bin/python -m src.agent --episodes 1500 --eval-episodes 300 --seed 42 --results-dir results/stage5

# Stage 6 (CO2): Symbolic Safety Shield forward/backward-chaining demo
.venv/bin/python -m src.shield

# Stage 7 (CO1): PEAS, Alpha-Beta pruning benchmark (d=1..4) & A* decoy placement
.venv/bin/python -m src.planner --results-dir results/stage7 --seed 42

# Stage 8: Full 5-seed baselines, component ablations, vary-k analysis & Wilcoxon tests
.venv/bin/python -m src.experiments --results-dir results/stage8

# Stage 9: Build IEEE 300 DPI PNG/PDF figures, LaTeX booktabs tables & results summary
.venv/bin/python paper/build_paper_artifacts.py
```

---

## Summary of Verified Results

Full verified tables and figures are exported to [paper/results_summary.md](file:///home/darshan/.gemini/antigravity/scratch/deceptinet/paper/results_summary.md), `paper/tables/table1_datasets.tex`–`table7_ablations.tex`, and `paper/figures/fig1`–`fig6` (`.png` + `.pdf`).

- **Dataset & Hybrid Calibration (Section 6):** Two-day real slice from the public **CyberLab Honeynet Dataset** (Zenodo `10.5281/zenodo.3687527`, CC-BY-4.0; **15,625** SSH sessions, of which 99.46% are zero-command auth probers). To evaluate multi-class post-auth adaptation transparently without skew collapse, Stage 3 pairs **336 real CyberLab sessions** (including all **86** real interactive sessions) with **1,800 Cowrie-calibrated synthetic sessions** (`N = 2,136`), discovering **6 CO4 attacker clusters** (`silhouette = 0.4715`, `DB = 0.8606`).
- **Early-Session Classification (CO3):** On the 6-class hybrid benchmark, attacker-type test accuracy rises from **93.69%** (CART, Macro-F1 `0.9398`) at $k=3$ to **98.83%** (Naive Bayes, Macro-F1 `0.9875`) at $k=5$ and **99.07%** (CART, Macro-F1 `0.9897`) at $k=10$.
- **Adversarial Lookahead & A* Decoy Placement (CO1):** Alpha-Beta pruning matches plain Minimax with `0.0` maximum value difference while expanding **2.10x** fewer nodes at $d=2$ (-52.47%), **6.18x** at $d=3$ (-83.82%), and **14.34x** at $d=4$ (-93.03%; **14.93x** wall-clock speedup). On the 15-node enterprise decoy graph, A* finds the optimal path (`cost = 9.89`, matching NetworkX exact optimum) expanding **6** nodes vs. **15** for Dijkstra (2.50x fewer) and **15** for BFS (suboptimal cost `16.85`).
- **5-Seed Multi-Seed Evaluation (Seeds `42, 101, 202, 303, 404`; Mean $\pm$ 95% $t$-CI):**
  - `Full_DeceptiNet` (Profile + Alpha-Beta + Q-Learning + Hard Shield): **20.27 $\pm$ 1.66** reward, **17.37** commands, **2.73** unique MITRE tactics, **0.000** unblocked violations, **100%** outbound blocked — ranking #1 in reward, commands, and unique MITRE tactics among all 9 Section 12 baselines (outperforming `Fixed_P2_realistic_server` at `18.89`, `RuleBasedPolicy` at `17.79`, `SARSA_DeceptiNet` at `16.16`, static `P0`/`P1`/`P3`/`P4`, and `RandomPolicy` at `-84.01`).
  - **Component Ablations:** Removing attacker profiling (`Ablation_No_Profiling`, 12 states) drops reward to **14.35 $\pm$ 2.69** (`-5.92`); removing Alpha-Beta lookahead (`Ablation_No_Minimax`) drops reward to **16.14 $\pm$ 4.69** (`-4.13`); removing the hard shield or relying solely on soft `-100` penalties (`Ablation_No_Shield`, `Ablation_Soft_Penalty_Only`) collapses reward to **-3.60 $\pm$ 1.60** with **0.118 unblocked violations/episode** and **0.0% outbound blocking**, confirming hard symbolic verification is indispensable.
  - **Early-$k$ Error Propagation:** Under empirical Stage 3 CO3 error rates, `Full_DeceptiNet` sustains **18.98 $\pm$ 2.10** at $k=3$ (`6.31%` noise), **17.51 $\pm$ 6.00** at $k=5$ (`1.17%` noise), and **20.42 $\pm$ 2.21** at $k=10$ (`0.93%` noise) while maintaining **0.000 unblocked violations** at every $k$.
