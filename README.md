# DeceptiNet

**DeceptiNet: A Neuro-Symbolic Reinforcement Learning Framework with Safety-Verified Persona Adaptation for Honeypot Deception**

> **Defensive research only.** This repository is built and evaluated strictly on public honeypot logs and an offline Gymnasium simulator. It contains no exploit code, malware, scanners, or live network/honeypot deployments.

## Project Scope & Architecture

DeceptiNet combines attacker profiling, game-theoretic lookahead, reinforcement learning, and logic-based safety verification:

1. **Log Parsing & Session Features (Stage 1–2):** Parse Cowrie SSH/Telnet JSON/JSONL logs into one row per session.
2. **Unsupervised Profiling (CO4, Stage 2):** Standardize features, apply PCA, cluster attacker types via K-Means (selected by silhouette score) + DBSCAN outlier detection + optional GMM.
3. **Early-Session Classification (CO3, Stage 3):** Predict attacker type and skill from the first `k` commands (CART, Naive Bayes, small MLP).
4. **Offline Simulator (Stage 4):** `HoneypotEnv` (Gymnasium) with Markov attacker models calibrated to log statistics.
5. **Persona Policy Learning (CO5, Stage 5):** Tabular Q-learning and SARSA (optional PPO) over 5 decoy personas (`P0`–`P4`).
6. **Logic Safety Shield (CO2, Stage 6):** Forward-chaining rule engine enforcing hard safety invariants plus backward-chaining explanations.
7. **Lookahead Planning (CO1, Stage 7):** Depth-limited Minimax with alpha-beta pruning and optional A* decoy placement.
8. **Experiments & Paper Artifacts (Stage 8–9):** Multi-seed baselines, ablations, confidence intervals, significance tests, and IEEE-ready plots/tables.

## Repository Structure

```text
deceptinet/
  data/
    raw/                   # Place downloaded Cowrie logs here (git-ignored)
    processed/             # Generated session tables & features (git-ignored)
    sample/                # Small deterministic sample Cowrie JSONL for tests
    dataset_search_report.md
  src/
    parse_logs.py          # Stage 1: Cowrie JSON/JSONL(.gz) parser -> session table
  notebooks/
  tests/
  results/
  paper/
  README.md
```

## Quick Start (Stage 1)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run tests
pytest

# Parse the included sample Cowrie log into a session table
python -m src.parse_logs data/sample/sample_cowrie.jsonl --output data/processed/sample_sessions.csv
```
