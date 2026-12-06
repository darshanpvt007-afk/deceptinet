"""Stage 1: Cowrie SSH/Telnet JSON log parser -> per-session table.

Defensive research only. Reads offline Cowrie JSON / JSONL / gzipped logs
and aggregates raw event streams into a reproducible one-row-per-session table.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import pandas as pd

SUPPORTED_SUFFIXES = (".json", ".jsonl", ".json.gz", ".jsonl.gz")
_CONNECT_DST_PORT_RE = re.compile(r"\([^()]*:(\d+)\)")
_BYTES_REPR_RE = re.compile(r"^b(['\"])(.*)\1$")

SESSION_COLUMNS = [
    "session_id",
    "sensor",
    "protocol",
    "src_ip",
    "src_port",
    "dst_port",
    "client_version",
    "start_time",
    "end_time",
    "duration_sec",
    "num_events",
    "num_login_attempts",
    "num_login_success",
    "num_login_failed",
    "failed_login_ratio",
    "distinct_usernames",
    "login_succeeded",
    "num_commands",
    "num_distinct_commands",
    "num_failed_commands",
    "mean_inter_command_sec",
    "num_file_downloads",
    "num_file_uploads",
    "num_outbound_requests",
    "commands_json",
    "command_timestamps_json",
]


@dataclass
class ParseStats:
    """Summary counters produced while parsing Cowrie log files."""

    files_processed: int = 0
    records_read: int = 0
    malformed_records: int = 0
    records_missing_session: int = 0
    sessions_parsed: int = 0


@dataclass
class _SessionAccumulator:
    session_id: str
    sensor: str = ""
    protocol: str = ""
    src_ip: str = ""
    src_port: int | None = None
    dst_port: int | None = None
    client_version: str = ""
    timestamps: list[datetime] = field(default_factory=list)
    closed_duration: float | None = None
    num_events: int = 0
    num_login_success: int = 0
    num_login_failed: int = 0
    usernames: set[str] = field(default_factory=set)
    commands: list[tuple[datetime | None, int, str]] = field(default_factory=list)
    fallback_commands: list[tuple[datetime | None, int, str]] = field(default_factory=list)
    num_failed_commands: int = 0
    num_file_downloads: int = 0
    num_file_uploads: int = 0
    num_outbound_requests: int = 0


def parse_timestamp(value: object) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _safe_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if val >= 0.0 else None


def _infer_protocol(protocol: str, dst_port: int | None, client_version: str) -> str:
    proto = protocol.strip().lower()
    if proto in {"ssh", "telnet"}:
        return proto
    if proto:
        return proto
    if dst_port in {23, 2323}:
        return "telnet"
    if dst_port in {22, 2222}:
        return "ssh"
    if client_version.upper().startswith("SSH-"):
        return "ssh"
    return "unknown"


def discover_log_files(paths: Sequence[str | Path]) -> list[Path]:
    """Expand files and directories into a deterministically sorted list of log files."""
    found: list[Path] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(f"Log path does not exist: {path}")
        if path.is_file():
            found.append(path)
        elif path.is_dir():
            for candidate in sorted(path.rglob("*")):
                if candidate.is_file() and candidate.name.lower().endswith(SUPPORTED_SUFFIXES):
                    found.append(candidate)
    # Deduplicate while preserving deterministic sorted order
    return sorted({p.resolve() for p in found})


def _clean_client_version(value: object) -> str:
    if not value:
        return ""
    text = str(value).strip()
    m = _BYTES_REPR_RE.match(text)
    if m:
        return m.group(2)
    return text


def _extract_command_input(event: dict) -> str:
    raw = event.get("input")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    msg = event.get("message")
    if isinstance(msg, str):
        stripped = msg.strip()
        for prefix in ("CMD:", "Command found:", "Command not found:"):
            if stripped.startswith(prefix):
                return stripped[len(prefix) :].strip()
    return ""


def _extract_dst_port_from_message(event: dict) -> int | None:
    msg = event.get("message")
    if not isinstance(msg, str):
        return None
    m = _CONNECT_DST_PORT_RE.search(msg)
    if m:
        return _safe_int(m.group(1))
    return None


def _yield_from_json_array(payload: list, stats: ParseStats) -> Iterator[dict]:
    """Yield event dicts from either flat event lists or CyberLab session-grouped lists."""
    for item in payload:
        if not isinstance(item, dict):
            stats.malformed_records += 1
            continue
        # Standard flat Cowrie event dict
        if "eventid" in item:
            stats.records_read += 1
            yield item
            continue
        # CyberLab daily format: {"<session_id>": [event1, event2, ...]}
        yielded_nested = False
        for key, val in item.items():
            if isinstance(val, list):
                yielded_nested = True
                for sub_event in val:
                    if isinstance(sub_event, dict):
                        if "session" not in sub_event and "session_id" not in sub_event:
                            sub_event = {**sub_event, "session_id": str(key)}
                        stats.records_read += 1
                        yield sub_event
                    else:
                        stats.malformed_records += 1
        if not yielded_nested:
            stats.records_read += 1
            yield item


def iter_cowrie_events(path: Path, stats: ParseStats) -> Iterator[dict]:
    """Yield parsed JSON event dicts from a Cowrie JSON, JSONL, or .gz file."""
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
        first_non_ws = ""
        while True:
            ch = handle.read(1)
            if not ch:
                return
            if not ch.isspace():
                first_non_ws = ch
                break

        handle.seek(0)
        if first_non_ws == "[":
            try:
                payload = json.load(handle)
            except json.JSONDecodeError:
                stats.malformed_records += 1
                return
            if isinstance(payload, list):
                yield from _yield_from_json_array(payload, stats)
            else:
                stats.malformed_records += 1
            return

        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                stats.malformed_records += 1
                continue
            if not isinstance(record, dict):
                stats.malformed_records += 1
                continue
            stats.records_read += 1
            yield record


def parse_events_to_sessions(
    events: Iterable[dict],
    stats: ParseStats | None = None,
) -> pd.DataFrame:
    """Aggregate an iterable of Cowrie event dicts into a per-session DataFrame."""
    if stats is None:
        stats = ParseStats()

    sessions: dict[str, _SessionAccumulator] = {}

    for seq_idx, event in enumerate(events):
        raw_sid = event.get("session")
        if raw_sid is None or str(raw_sid).strip() == "":
            raw_sid = event.get("session_id")
        if raw_sid is None or str(raw_sid).strip() == "":
            stats.records_missing_session += 1
            continue

        sid = str(raw_sid).strip()
        acc = sessions.get(sid)
        if acc is None:
            acc = _SessionAccumulator(session_id=sid)
            sessions[sid] = acc

        acc.num_events += 1
        ts = parse_timestamp(event.get("timestamp"))
        if ts is not None:
            acc.timestamps.append(ts)

        if not acc.sensor and event.get("sensor"):
            acc.sensor = str(event["sensor"])
        if not acc.src_ip:
            src_ip = event.get("src_ip") or event.get("src_ip_identifier")
            if src_ip:
                acc.src_ip = str(src_ip)
        if acc.src_port is None:
            acc.src_port = _safe_int(event.get("src_port"))
        if acc.dst_port is None:
            acc.dst_port = _safe_int(event.get("dst_port"))
        if not acc.protocol and event.get("protocol"):
            acc.protocol = str(event["protocol"])

        eventid = str(event.get("eventid", "")).strip()

        if eventid == "cowrie.session.connect" and acc.dst_port is None:
            acc.dst_port = _extract_dst_port_from_message(event)
        elif eventid == "cowrie.client.version":
            version = event.get("version") or event.get("ssh_client_version")
            cleaned = _clean_client_version(version)
            if cleaned and not acc.client_version:
                acc.client_version = cleaned
        elif eventid == "cowrie.login.success":
            acc.num_login_success += 1
            if event.get("username") is not None:
                acc.usernames.add(str(event["username"]))
        elif eventid == "cowrie.login.failed":
            acc.num_login_failed += 1
            if event.get("username") is not None:
                acc.usernames.add(str(event["username"]))
        elif eventid == "cowrie.command.input":
            cmd_clean = _extract_command_input(event)
            if cmd_clean:
                acc.commands.append((ts, seq_idx, cmd_clean))
        elif eventid == "cowrie.command.success":
            cmd_clean = _extract_command_input(event)
            if cmd_clean:
                acc.fallback_commands.append((ts, seq_idx, cmd_clean))
        elif eventid == "cowrie.command.failed":
            acc.num_failed_commands += 1
            cmd_clean = _extract_command_input(event)
            if cmd_clean:
                acc.fallback_commands.append((ts, seq_idx, cmd_clean))
        elif eventid == "cowrie.session.file_download":
            acc.num_file_downloads += 1
        elif eventid == "cowrie.session.file_upload":
            acc.num_file_uploads += 1
        elif eventid == "cowrie.direct-tcpip.request":
            acc.num_outbound_requests += 1
        elif eventid == "cowrie.session.closed":
            closed_dur = _safe_float(event.get("duration"))
            if closed_dur is not None:
                acc.closed_duration = closed_dur

    rows: list[dict] = []
    for acc in sessions.values():
        start_dt = min(acc.timestamps) if acc.timestamps else None
        end_dt = max(acc.timestamps) if acc.timestamps else None

        if acc.closed_duration is not None:
            duration_sec = acc.closed_duration
        elif start_dt is not None and end_dt is not None:
            duration_sec = max(0.0, (end_dt - start_dt).total_seconds())
        else:
            duration_sec = 0.0

        # Prefer canonical cowrie.command.input; fall back to command.success/failed
        # when older Cowrie deployments omit command.input events.
        raw_cmd_list = acc.commands if acc.commands else acc.fallback_commands
        ordered_cmds = sorted(
            raw_cmd_list,
            key=lambda item: (item[0] is None, item[0] or datetime.max.replace(tzinfo=timezone.utc), item[1]),
        )
        cmd_strings = [c[2] for c in ordered_cmds]
        cmd_dts = [c[0] for c in ordered_cmds if c[0] is not None]

        if len(cmd_dts) >= 2:
            deltas = [
                max(0.0, (cmd_dts[i] - cmd_dts[i - 1]).total_seconds())
                for i in range(1, len(cmd_dts))
            ]
            mean_inter_cmd = sum(deltas) / len(deltas)
        else:
            mean_inter_cmd = 0.0

        cmd_rel_times = [
            round(max(0.0, (c[0] - start_dt).total_seconds()), 4)
            if (c[0] is not None and start_dt is not None)
            else None
            for c in ordered_cmds
        ]

        login_attempts = acc.num_login_success + acc.num_login_failed
        failed_ratio = (acc.num_login_failed / login_attempts) if login_attempts > 0 else 0.0

        protocol = _infer_protocol(acc.protocol, acc.dst_port, acc.client_version)

        rows.append(
            {
                "session_id": acc.session_id,
                "sensor": acc.sensor,
                "protocol": protocol,
                "src_ip": acc.src_ip,
                "src_port": acc.src_port,
                "dst_port": acc.dst_port,
                "client_version": acc.client_version,
                "start_time": start_dt.isoformat() if start_dt else "",
                "end_time": end_dt.isoformat() if end_dt else "",
                "duration_sec": round(duration_sec, 4),
                "num_events": acc.num_events,
                "num_login_attempts": login_attempts,
                "num_login_success": acc.num_login_success,
                "num_login_failed": acc.num_login_failed,
                "failed_login_ratio": round(failed_ratio, 6),
                "distinct_usernames": len(acc.usernames),
                "login_succeeded": acc.num_login_success > 0,
                "num_commands": len(cmd_strings),
                "num_distinct_commands": len(set(cmd_strings)),
                "num_failed_commands": acc.num_failed_commands,
                "mean_inter_command_sec": round(mean_inter_cmd, 4),
                "num_file_downloads": acc.num_file_downloads,
                "num_file_uploads": acc.num_file_uploads,
                "num_outbound_requests": acc.num_outbound_requests,
                "commands_json": json.dumps(cmd_strings),
                "command_timestamps_json": json.dumps(cmd_rel_times),
            }
        )

    df = pd.DataFrame(rows, columns=SESSION_COLUMNS)
    if not df.empty:
        df = df.sort_values(by=["start_time", "session_id"], kind="mergesort").reset_index(drop=True)

    stats.sessions_parsed = len(df)
    return df


def parse_log_files(paths: Sequence[str | Path]) -> tuple[pd.DataFrame, ParseStats]:
    """Parse one or more Cowrie log files or directories into a session table."""
    files = discover_log_files(paths)
    stats = ParseStats()

    def _event_stream() -> Iterator[dict]:
        for file_path in files:
            stats.files_processed += 1
            yield from iter_cowrie_events(file_path, stats)

    df = parse_events_to_sessions(_event_stream(), stats=stats)
    return df, stats


def save_session_table(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Save the session table to CSV or Parquet based on file extension."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".parquet":
        df.to_parquet(out, index=False)
    else:
        df.to_csv(out, index=False)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Parse Cowrie SSH/Telnet JSON logs into a one-row-per-session table."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Input Cowrie log files (.json, .jsonl, .json.gz) or directories.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="data/processed/sessions.csv",
        help="Output path (.csv or .parquet). Default: data/processed/sessions.csv",
    )
    args = parser.parse_args(argv)

    df, stats = parse_log_files(args.inputs)
    saved_path = save_session_table(df, args.output)
    print(
        f"Parsed {stats.sessions_parsed} sessions from {stats.files_processed} file(s) "
        f"({stats.records_read} events read, {stats.malformed_records} malformed skipped, "
        f"{stats.records_missing_session} without session_id) -> {saved_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
