"""Stage 2: Per-session feature engineering and MITRE-aligned command categorization.

Transforms a Stage 1 session table into numeric ML features for CO4 profiling
and provides prefix-based (first-k command) helpers reused in Stage 3 (CO3).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

# Split compound shell commands (e.g. "cd /tmp; wget ... && chmod +x a || rm a")
_SUBCOMMAND_SPLIT_RE = re.compile(r"\s*(?:&&|\|\||;|\n)\s*")

# MITRE ATT&CK-aligned command category patterns (defensive classification only)
COMMAND_CATEGORY_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "reconnaissance": (
        re.compile(r"\b(uname|whoami|id|hostname|arch|nproc|uptime|w|who|last|env|printenv)\b", re.I),
        re.compile(r"\b(lscpu|lspci|lsusb|lsblk|free|df|du|ps|top|htop|netstat|ss|ifconfig|ip\s+a|route|arp)\b", re.I),
        re.compile(r"\bcat\s+(/proc/|/etc/(passwd|issue|os-release|hosts|shadow|group))", re.I),
        re.compile(r"\b(ls|dir|pwd|find|locate|which|whereis|file|stat|dmesg)\b", re.I),
    ),
    "file_download": (
        re.compile(r"\b(wget|curl|tftp|ftpget|fetch|scp|sftp|lwp-download|lynx|links)\b", re.I),
        re.compile(r"\bbusybox\s+(wget|tftp|ftpget)\b", re.I),
        re.compile(r"/dev/tcp/|https?://|ftp://", re.I),
    ),
    "execution": (
        re.compile(r"\bchmod\s+[0-7]*[1357]|\bchmod\s+[^\s]*\+x\b", re.I),
        re.compile(r"(?:^|\s)\./[^\s]+", re.I),
        re.compile(r"(?:^|[\s|/])(sh|bash|ash|dash|perl|python\d*|php|ruby|awk|exec|nohup|setsid|eval)(?:\s|$)", re.I),
        re.compile(r"\bbusybox\s+[A-Z0-9_]+\b"),
    ),
    "persistence": (
        re.compile(r"\b(crontab|atq|systemctl|service|chkconfig|update-rc\.d)\b", re.I),
        re.compile(r"/etc/cron|/etc/rc\.local|/etc/init\.d|/etc/systemd|\.ssh/authorized_keys|/\.ssh\b", re.I),
        re.compile(r"\b(useradd|adduser|usermod|passwd|chpasswd)\b", re.I),
        re.compile(r"\.(bashrc|bash_profile|profile)\b", re.I),
    ),
    "cleanup": (
        re.compile(r"\bhistory\s+-[cwn]\b|\bunset\s+HIST|\bexport\s+HIST(FILE|SIZE|FILESIZE)=", re.I),
        re.compile(r"\b(rm\s+-[rf]+|rm\s+/tmp|shred|wipe)\b", re.I),
        re.compile(r"\b(killall|pkill|iptables\s+-F)\b|>\s*/var/log/", re.I),
    ),
}

MITRE_CATEGORY_MAP: dict[str, str] = {
    "reconnaissance": "TA0007_Discovery",
    "file_download": "TA0011_Command_and_Control_Ingress_Tool_Transfer",
    "execution": "TA0002_Execution",
    "persistence": "TA0003_Persistence",
    "cleanup": "TA0005_Defense_Evasion",
}

PROFILING_FEATURE_COLUMNS: list[str] = [
    "num_login_attempts",
    "failed_login_ratio",
    "distinct_usernames",
    "login_succeeded_int",
    "num_commands",
    "num_distinct_commands",
    "unique_command_ratio",
    "num_failed_commands",
    "duration_sec",
    "mean_inter_command_sec",
    "commands_per_sec",
    "cmd_recon_count",
    "cmd_download_count",
    "cmd_execute_count",
    "cmd_persistence_count",
    "cmd_cleanup_count",
    "unique_cmd_categories",
    "has_download_cmd",
    "has_execute_cmd",
    "has_download_or_execute",
    "num_file_downloads",
    "num_outbound_requests",
    "src_port_filled",
    "is_ssh",
    "is_telnet",
]

# Heavy-tailed non-negative features transformed with log1p before standardization
LOG1P_FEATURE_COLUMNS: set[str] = {
    "num_login_attempts",
    "distinct_usernames",
    "num_commands",
    "num_distinct_commands",
    "num_failed_commands",
    "duration_sec",
    "mean_inter_command_sec",
    "commands_per_sec",
    "cmd_recon_count",
    "cmd_download_count",
    "cmd_execute_count",
    "cmd_persistence_count",
    "cmd_cleanup_count",
    "num_file_downloads",
    "num_outbound_requests",
}


def split_subcommands(command_line: str) -> list[str]:
    """Split a compound shell input line into individual subcommands."""
    if not isinstance(command_line, str) or not command_line.strip():
        return []
    parts = [p.strip() for p in _SUBCOMMAND_SPLIT_RE.split(command_line) if p.strip()]
    return parts if parts else [command_line.strip()]


def categorize_subcommand(subcommand: str) -> set[str]:
    """Return the set of behavioral categories matched by a single subcommand."""
    matched: set[str] = set()
    if not subcommand:
        return matched
    for category, patterns in COMMAND_CATEGORY_PATTERNS.items():
        if any(pat.search(subcommand) for pat in patterns):
            matched.add(category)
    return matched


def summarize_commands(commands: Sequence[str]) -> dict[str, int]:
    """Compute category counts and indicator flags across a list of shell commands."""
    counts = {
        "cmd_recon_count": 0,
        "cmd_download_count": 0,
        "cmd_execute_count": 0,
        "cmd_persistence_count": 0,
        "cmd_cleanup_count": 0,
        "num_subcommands": 0,
    }
    observed_categories: set[str] = set()

    for line in commands:
        for sub in split_subcommands(line):
            counts["num_subcommands"] += 1
            cats = categorize_subcommand(sub)
            observed_categories.update(cats)
            if "reconnaissance" in cats:
                counts["cmd_recon_count"] += 1
            if "file_download" in cats:
                counts["cmd_download_count"] += 1
            if "execution" in cats:
                counts["cmd_execute_count"] += 1
            if "persistence" in cats:
                counts["cmd_persistence_count"] += 1
            if "cleanup" in cats:
                counts["cmd_cleanup_count"] += 1

    counts["unique_cmd_categories"] = len(observed_categories)
    counts["has_download_cmd"] = int(counts["cmd_download_count"] > 0)
    counts["has_execute_cmd"] = int(counts["cmd_execute_count"] > 0)
    counts["has_download_or_execute"] = int(
        counts["cmd_download_count"] > 0 or counts["cmd_execute_count"] > 0
    )
    return counts


def parse_commands_json(value: object) -> list[str]:
    """Safely decode the commands_json column into a list of strings."""
    if isinstance(value, list):
        return [str(x) for x in value]
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return []
    if isinstance(parsed, list):
        return [str(x) for x in parsed]
    return []


def parse_timestamps_json(value: object) -> list[float]:
    """Safely decode command_timestamps_json into a list of relative floats."""
    if isinstance(value, list):
        return [float(x) for x in value if x is not None]
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return []
    if isinstance(parsed, list):
        out: list[float] = []
        for x in parsed:
            if x is not None:
                try:
                    out.append(float(x))
                except (TypeError, ValueError):
                    pass
        return out
    return []


PREFIX_NUMERIC_COLUMNS: list[str] = [
    "num_login_attempts",
    "failed_login_ratio",
    "distinct_usernames",
    "login_succeeded_int",
    "is_ssh",
    "is_telnet",
    "src_port_filled",
    "prefix_num_commands",
    "prefix_num_distinct_commands",
    "prefix_unique_command_ratio",
    "prefix_elapsed_sec",
    "prefix_mean_inter_command_sec",
    "prefix_cmd_recon_count",
    "prefix_cmd_download_count",
    "prefix_cmd_execute_count",
    "prefix_cmd_persistence_count",
    "prefix_cmd_cleanup_count",
    "prefix_unique_cmd_categories",
    "prefix_has_download_cmd",
    "prefix_has_execute_cmd",
    "prefix_has_download_or_execute",
    "prefix_avg_cmd_length",
]


def extract_prefix_features(sessions_df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Extract strictly leak-free features observable from only the first k commands.

    Uses only pre-command connection/auth indicators plus commands[:k] and
    command_timestamps[:k]. Never reads full session duration, commands beyond k,
    or post-k file downloads.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    rows: list[dict] = []
    has_ts_col = "command_timestamps_json" in sessions_df.columns

    for _, row in sessions_df.iterrows():
        cmds = parse_commands_json(row.get("commands_json", "[]"))[:k]
        ts_list = parse_timestamps_json(row.get("command_timestamps_json", "[]"))[: len(cmds)] if has_ts_col else []

        summary = summarize_commands(cmds)
        n_cmds = len(cmds)
        n_dist = len(set(cmds))
        uniq_ratio = (n_dist / n_cmds) if n_cmds > 0 else 0.0

        if len(ts_list) >= 2:
            deltas = [max(0.0, ts_list[i] - ts_list[i - 1]) for i in range(1, len(ts_list))]
            mean_ic = sum(deltas) / len(deltas)
            elapsed = max(0.0, ts_list[-1])
        elif len(ts_list) == 1:
            mean_ic = 0.0
            elapsed = max(0.0, ts_list[0])
        else:
            mean_ic = 0.0
            elapsed = 0.0

        avg_len = (sum(len(c) for c in cmds) / n_cmds) if n_cmds > 0 else 0.0

        proto = str(row.get("protocol", "")).strip().lower()
        login_attempts = float(row.get("num_login_attempts", 0.0) or 0.0)
        failed_ratio = float(row.get("failed_login_ratio", 0.0) or 0.0)
        distinct_users = float(row.get("distinct_usernames", 0.0) or 0.0)
        login_ok = int(bool(row.get("login_succeeded", False)))
        raw_port = row.get("src_port", 0.0)
        src_port = 0.0 if pd.isna(raw_port) else float(raw_port)

        rows.append(
            {
                "num_login_attempts": login_attempts,
                "failed_login_ratio": failed_ratio,
                "distinct_usernames": distinct_users,
                "login_succeeded_int": login_ok,
                "is_ssh": int(proto == "ssh"),
                "is_telnet": int(proto == "telnet"),
                "src_port_filled": src_port,
                "prefix_num_commands": n_cmds,
                "prefix_num_distinct_commands": n_dist,
                "prefix_unique_command_ratio": uniq_ratio,
                "prefix_elapsed_sec": elapsed,
                "prefix_mean_inter_command_sec": mean_ic,
                "prefix_cmd_recon_count": summary["cmd_recon_count"],
                "prefix_cmd_download_count": summary["cmd_download_count"],
                "prefix_cmd_execute_count": summary["cmd_execute_count"],
                "prefix_cmd_persistence_count": summary["cmd_persistence_count"],
                "prefix_cmd_cleanup_count": summary["cmd_cleanup_count"],
                "prefix_unique_cmd_categories": summary["unique_cmd_categories"],
                "prefix_has_download_cmd": summary["has_download_cmd"],
                "prefix_has_execute_cmd": summary["has_execute_cmd"],
                "prefix_has_download_or_execute": summary["has_download_or_execute"],
                "prefix_avg_cmd_length": avg_len,
                "prefix_text": " ; ".join(cmds) if cmds else "__no_commands__",
            }
        )

    return pd.DataFrame(rows, index=sessions_df.index)


def extract_session_features(sessions_df: pd.DataFrame) -> pd.DataFrame:
    """Build the Stage 2 feature table (one row per session) from a Stage 1 session table."""
    df = sessions_df.copy()
    if df.empty:
        for col in PROFILING_FEATURE_COLUMNS + ["num_subcommands"]:
            if col not in df.columns:
                df[col] = pd.Series(dtype=float)
        return df

    cmd_summaries = [summarize_commands(parse_commands_json(val)) for val in df["commands_json"]]
    cmd_df = pd.DataFrame(cmd_summaries, index=df.index)

    for col in cmd_df.columns:
        df[col] = cmd_df[col]

    # Incorporate Cowrie's explicit file_download events into download indicators
    file_dl = pd.to_numeric(df["num_file_downloads"], errors="coerce").fillna(0).astype(int)
    df["has_download_cmd"] = ((df["cmd_download_count"] > 0) | (file_dl > 0)).astype(int)
    df["has_download_or_execute"] = (
        (df["has_download_cmd"] > 0) | (df["has_execute_cmd"] > 0)
    ).astype(int)

    # Numeric hygiene and derived ratios
    df["login_succeeded_int"] = df["login_succeeded"].astype(bool).astype(int)
    num_cmds = pd.to_numeric(df["num_commands"], errors="coerce").fillna(0.0)
    num_distinct = pd.to_numeric(df["num_distinct_commands"], errors="coerce").fillna(0.0)
    duration = pd.to_numeric(df["duration_sec"], errors="coerce").fillna(0.0).clip(lower=0.0)

    df["unique_command_ratio"] = np.where(num_cmds > 0, num_distinct / np.maximum(num_cmds, 1.0), 0.0)
    df["commands_per_sec"] = np.where(num_cmds > 0, num_cmds / np.maximum(duration, 0.1), 0.0)
    df["src_port_filled"] = pd.to_numeric(df["src_port"], errors="coerce").fillna(0.0)

    proto = df["protocol"].astype(str).str.strip().str.lower()
    df["is_ssh"] = (proto == "ssh").astype(int)
    df["is_telnet"] = (proto == "telnet").astype(int)

    # Ensure every profiling feature column is finite float/int
    for col in PROFILING_FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    return df


def build_feature_matrix(
    features_df: pd.DataFrame,
    feature_columns: Sequence[str] = PROFILING_FEATURE_COLUMNS,
    apply_log1p: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Return a clean numeric matrix X and active feature column list for clustering."""
    cols = list(feature_columns)
    mat = features_df[cols].astype(float).to_numpy(copy=True)
    if apply_log1p:
        for idx, col in enumerate(cols):
            if col in LOG1P_FEATURE_COLUMNS:
                mat[:, idx] = np.log1p(np.maximum(mat[:, idx], 0.0))
    return mat, cols


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract Stage 2 per-session features.")
    parser.add_argument("input_csv", help="Stage 1 sessions CSV path.")
    parser.add_argument(
        "-o",
        "--output",
        default="data/processed/session_features.csv",
        help="Output features CSV path.",
    )
    args = parser.parse_args(argv)

    sessions_df = pd.read_csv(args.input_csv)
    features_df = extract_session_features(sessions_df)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(out, index=False)
    print(f"Extracted {len(PROFILING_FEATURE_COLUMNS)} features for {len(features_df)} sessions -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
