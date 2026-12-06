# Stage 0: Public SSH/Telnet Honeypot Dataset Search Report

Search conducted across **Zenodo**, **Kaggle**, and **IEEE DataPort** for public SSH/Telnet honeypot session logs (Cowrie JSON preferred). All metadata below is strictly verified from indexed repository listings; fields not reported in public metadata are explicitly marked as unverified until downloaded.

## Candidate Datasets

| # | Dataset Name | Platform & Identifier | Size | Date Range | License | Format | Number of Sessions |
|---|---|---|---|---|---|---|---|
| 1 | **Deployment of 160 Cowrie SSH honeypot instances across four distinct configurations** (Mikuláš et al., 2026) | Zenodo (`10.5281/zenodo.21260400`) / *Nature Scientific Data* (`10.1038/s41597-026-08668-0`) | 28.7 GB (compressed archive) | Continuous 50-day collection period (published July 2026) | CC-BY-4.0 | Compressed Cowrie JSON/JSONL (`data_all.zip`, `session_aggregation.jsonl.gz`) + transferred file artifacts (`transferred_files.zip`) | >38,000,000 SSH sessions (>211M event records, 214,000+ unique source IPs) |
| 2 | **CyberLab Honeynet Dataset** (Univ. of Ljubljana) | Zenodo (`10.5281/zenodo.3687527`) | 10.0 GB compressed on Zenodo (~200+ GB raw across ~50 nodes) | May 2019 – February 2020 | CC-BY-4.0 | Daily gzip-compressed Cowrie JSON files (`*.json.gz`), SSH & Telnet | Not stated as a single total in listing (multi-month telemetry across ~50 nodes; countable from daily JSON files after download) |
| 3 | **Global SSH & Telnet Honeypot Logs (Cowrie)** (`nlaha11`) | Kaggle | Exact byte size not listed in search metadata (10 geographic VM directories; lightweight scale) | Several days (staggered VM start timestamps) | CC BY-SA 4.0 | Raw Cowrie JSON logs across 10 regional directories (SSH & Telnet) | Not stated in listing (requires download & parser inspection) |
| 4 | **Medium-interaction SSH honeypot data** (Azure / Oracle cloud variants) | Kaggle | Exact byte size not listed in search metadata (single-server 2-week captures) | 2 weeks (14 days) per server deployment | CC0: Public Domain (Azure variant); Unknown/Unspecified (Oracle variant) | Cowrie JSON (`cowrie.json` / `json_log/`), SQLite (`cowrie.db`), CSV summaries, `tty/` replays, downloaded payloads | Not stated in listing (requires download & parser inspection) |
| 5 | **IoT-BDA Botnet Analysis Dataset** (Trajanovski & Zhang, 2021) | IEEE DataPort (`10.21227/sf59-sz80`) | 4,077 unique IoT botnet samples (exact byte size not listed) | 7-month capture period (published 2021) | IEEE DataPort standard terms (non-commercial research) | PCAP, ELF binaries, sandbox syscall/behavior text & JSON logs (**not** raw Cowrie session JSON) | N/A for Cowrie sessions (4,077 botnet samples) |

## Decision Gate Assessment (Section 6)

- **IEEE DataPort finding:** Direct search of IEEE DataPort did not yield standalone raw Cowrie SSH/Telnet JSON session logs; the closest indexed honeypot dataset is IoT-BDA (`10.21227/sf59-sz80`), which focuses on captured malware binaries/PCAPs rather than raw Cowrie command-session logs.
- **Primary recommendation:** Both Zenodo datasets comfortably clear the "few thousand real sessions" threshold:
  - **Best primary source (SSH, pre-aggregated + raw, multi-configuration):** **Dataset #1** (`10.5281/zenodo.21260400`, CC-BY-4.0) provides >38M real Cowrie sessions and includes `session_aggregation.jsonl.gz`, making laptop-scale stratified sampling straightforward without unpacking all 28.7 GB.
  - **Best SSH + Telnet multi-month source:** **Dataset #2** (`10.5281/zenodo.3687527`, CC-BY-4.0) offers daily `.json.gz` files, allowing download/processing of a reproducible multi-day slice (e.g., 1–2 weeks) on a laptop while preserving both SSH and Telnet protocols.
  - **Fastest lightweight download for quick prototyping:** **Dataset #3** or **Dataset #4 (Azure CC0 variant)** on Kaggle.
- **Offline/CI fallback:** Until a downloaded subset is placed in `data/raw/`, `data/sample/sample_cowrie.jsonl` provides a realistic, deterministic Cowrie JSONL fixture for Stage 1 testing, and Stage 2+ can either ingest any downloaded Cowrie `.json`/`.jsonl`/`.json.gz` files in `data/raw/` or use a clearly documented synthetic fallback calibrated to Cowrie statistics.
