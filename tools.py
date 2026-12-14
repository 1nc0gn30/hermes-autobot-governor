"""Core persistence, lifecycle hooks, tools, and slash command for Hermes AutoBot Governor."""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import sqlite3
import threading
from contextlib import closing, suppress
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .governor_math import (
    GovernorAxes,
    GovernorConfig,
    evaluate_axes,
    format_nudge_context,
    guidance_for_state,
    schmitt_next_state,
)

PLUGIN_NAME = "autobot-governor"
PLUGIN_VERSION = "1.1.0"
DB_FILENAME = "governor.db"
MAX_RECENT_TOOLS = 50
MAX_TOKEN_SAMPLES = 20
MAX_TRAJECTORY_TRANSITIONS = 10
MAX_SESSIONS_RETAINED = 1000
MAX_TRANSITIONS_RETAINED = 5000
MAX_DISTINCT_TOOLS_PER_SESSION = 256
MAX_SESSION_ID_LEN = 128
MAX_GOAL_LEN = 1000
MAX_RAW_GOAL_LEN = 10_000
MAX_OPEN_ITEMS = 20
MAX_RAW_OPEN_ITEMS = 100
MAX_OPEN_ITEM_LEN = 300
MAX_RAW_OPEN_ITEM_LEN = 2_000
MAX_ERROR_HINT_LEN = 120
MAX_RESULT_INSPECT_CHARS = 65_536
MAX_REDACT_INPUT_CHARS = 65_536
MAX_HANDOFF_MARKDOWN_CHARS = 8_192
MAX_SLASH_ARGS_LEN = 4_096
MAX_SQLITE_INT = 1_000_000_000_000

_CTX_LOCK = threading.RLock()
_DB_LOCK = threading.RLock()
_CTX: Any = None
_UNSET = object()

# Fallback secret and local-path scrubbing patterns (defense-in-depth alongside ctx.redact_text).
# Every pattern avoids nested quantifiers to remain strictly linear-time (ReDoS-safe).
_RE_PEM_BLOCK = re.compile(
    r"-{5}BEGIN\s+[A-Z0-9 ]{1,48}KEY-{5}[\s\S]{0,16384}?-{5}END\s+[A-Z0-9 ]{1,48}KEY-{5}"
)
_RE_AUTH_SCHEME = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}")
_RE_KV_SECRET = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|secret[_-]?key|"
    r"client[_-]?secret|auth[_-]?token|bot[_-]?token|bearer[_-]?token|"
    r"signing[_-]?secret|webhook[_-]?secret|password|passwd|private[_-]?key|secret)\s*([:=])\s*"
    r"['\"]?[^\s'\",;}{]{6,}['\"]?"
)
_RE_KV_TOKEN = re.compile(
    r"(?i)\b(token)\s*([:=])\s*['\"]?([A-Za-z0-9._~+/=-]{12,})['\"]?"
)
_RE_PREFIXED_API_KEY = re.compile(r"\b[sp]k[-_][A-Za-z0-9_-]{14,}\b")
_RE_GH_TOKEN = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{16,}|github_pat_[A-Za-z0-9_]{20,})\b")
_RE_AWS_KEY = re.compile(r"\b(?:AK|AS)IA[0-9A-Z]{16}\b")
_RE_GOOGLE_KEY = re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")
_RE_SLACK_TOKEN = re.compile(r"\bxo[x][baprs]-[A-Za-z0-9-]{10,}\b")
_RE_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_RE_OTHER_TOKEN = re.compile(
    r"\b(?:hf_[A-Za-z0-9]{20,}|npm_[A-Za-z0-9]{20,}|pypi-[A-Za-z0-9_-]{20,})\b"
)
_RE_URL_CREDS = re.compile(r"([A-Za-z][A-Za-z0-9+.-]{1,15}://)([^/\s:@]*):([^/\s:@]+)@")
_RE_URL_QUERY_SECRET = re.compile(
    r"(?i)([?&](?:api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|key|"
    r"password|passwd|sig|signature|client_secret)=)([^&\s#]+)"
)
_RE_HOME_PATH = re.compile(
    r"(?:/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|(?i:[A-Za-z]:[\\/]+Users[\\/]+[A-Za-z0-9._-]+))"
)
_RE_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_RE_CTRL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_RE_WHITESPACE = re.compile(r"\s+")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'active',
    state TEXT NOT NULL DEFAULT 'CALM',
    composite_score REAL NOT NULL DEFAULT 0.0,
    context_pressure REAL NOT NULL DEFAULT 0.0,
    focus_entropy REAL NOT NULL DEFAULT 0.0,
    tool_churn REAL NOT NULL DEFAULT 0.0,
    error_streak_score REAL NOT NULL DEFAULT 0.0,
    compaction_burn REAL NOT NULL DEFAULT 0.0,
    approx_input_tokens INTEGER NOT NULL DEFAULT 0,
    context_length INTEGER NOT NULL DEFAULT 0,
    max_tokens INTEGER NOT NULL DEFAULT 0,
    total_input_tokens INTEGER NOT NULL DEFAULT 0,
    total_output_tokens INTEGER NOT NULL DEFAULT 0,
    api_call_count INTEGER NOT NULL DEFAULT 0,
    token_burn_velocity REAL NOT NULL DEFAULT 0.0,
    compaction_count INTEGER NOT NULL DEFAULT 0,
    compaction_tokens_dropped INTEGER NOT NULL DEFAULT 0,
    last_compaction_before INTEGER NOT NULL DEFAULT 0,
    last_compaction_after INTEGER NOT NULL DEFAULT 0,
    tool_call_count INTEGER NOT NULL DEFAULT 0,
    tool_error_count INTEGER NOT NULL DEFAULT 0,
    consecutive_errors INTEGER NOT NULL DEFAULT 0,
    max_consecutive_errors INTEGER NOT NULL DEFAULT 0,
    recent_tools_json TEXT NOT NULL DEFAULT '[]',
    tool_counts_json TEXT NOT NULL DEFAULT '{}',
    tool_errors_json TEXT NOT NULL DEFAULT '{}',
    recent_token_samples_json TEXT NOT NULL DEFAULT '[]',
    model TEXT NOT NULL DEFAULT '',
    platform TEXT NOT NULL DEFAULT '',
    last_end_reason TEXT NOT NULL DEFAULT '',
    nudge_count INTEGER NOT NULL DEFAULT 0,
    started_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    ended_at TEXT
);

CREATE TABLE IF NOT EXISTS transitions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    from_state TEXT NOT NULL,
    to_state TEXT NOT NULL,
    composite_score REAL NOT NULL,
    context_pressure REAL NOT NULL,
    focus_entropy REAL NOT NULL,
    tool_churn REAL NOT NULL,
    error_streak_score REAL NOT NULL,
    compaction_burn REAL NOT NULL,
    trigger_hook TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sessions_updated ON sessions(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_transitions_session ON transitions(session_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_transitions_created ON transitions(id DESC);
"""


def bind_context(ctx: Any) -> None:
    """Bind or unbind the active Hermes PluginContext."""
    global _CTX
    with _CTX_LOCK:
        _CTX = ctx


def shutdown() -> None:
    """Unload hook cleanup: synchronize in-flight storage locks and unbind PluginContext."""
    with _DB_LOCK:
        bind_context(None)


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _ok(payload: dict[str, Any]) -> str:
    return json.dumps({"ok": True, **payload}, ensure_ascii=False)


def _err(code: str, message: str, **extra: Any) -> str:
    body: dict[str, Any] = {"code": code, "message": _redact_text(message)}
    body.update(extra)
    return json.dumps({"ok": False, "error": body}, ensure_ascii=False)


def _redact_kv_token(match: re.Match[str]) -> str:
    if any(ch.isalpha() for ch in match.group(3)):
        return f"{match.group(1)}{match.group(2)}[REDACTED]"
    return match.group(0)


def _redact_text(text: str) -> str:
    """Redact secrets and user home paths using ctx.redact_text(force=True) + fallback regexes."""
    if not isinstance(text, str) or not text:
        return ""
    out = text[:MAX_REDACT_INPUT_CHARS] if len(text) > MAX_REDACT_INPUT_CHARS else text
    with _CTX_LOCK:
        ctx = _CTX
    if ctx is not None and hasattr(ctx, "redact_text"):
        try:
            redacted = ctx.redact_text(out, force=True)
            if isinstance(redacted, str):
                out = redacted
        except Exception:
            pass
    out = _RE_PEM_BLOCK.sub("[REDACTED_PRIVATE_KEY]", out)
    out = _RE_URL_CREDS.sub(r"\1[REDACTED]:[REDACTED]@", out)
    out = _RE_URL_QUERY_SECRET.sub(r"\1[REDACTED]", out)
    out = _RE_AUTH_SCHEME.sub(r"\1 [REDACTED]", out)
    out = _RE_KV_SECRET.sub(r"\1\2[REDACTED]", out)
    out = _RE_KV_TOKEN.sub(_redact_kv_token, out)
    out = _RE_JWT.sub("[REDACTED_TOKEN]", out)
    out = _RE_PREFIXED_API_KEY.sub("[REDACTED_TOKEN]", out)
    out = _RE_GH_TOKEN.sub("[REDACTED_TOKEN]", out)
    out = _RE_AWS_KEY.sub("[REDACTED_KEY]", out)
    out = _RE_GOOGLE_KEY.sub("[REDACTED_KEY]", out)
    out = _RE_SLACK_TOKEN.sub("[REDACTED_TOKEN]", out)
    out = _RE_OTHER_TOKEN.sub("[REDACTED_TOKEN]", out)
    out = _RE_HOME_PATH.sub("~", out)
    return out


def _sanitize_single_line(text: str, max_len: int) -> str:
    """Strip ANSI escapes, redact secrets/home paths, remove control chars, and cap length."""
    if not isinstance(text, str) or not text:
        return ""
    cleaned = _RE_ANSI_ESCAPE.sub("", text)
    cleaned = _redact_text(cleaned)
    cleaned = _RE_CTRL_CHARS.sub(" ", cleaned)
    cleaned = _RE_WHITESPACE.sub(" ", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip()
    return cleaned


def _load_config_with_explicit() -> tuple[GovernorConfig, bool]:
    """Load validated GovernorConfig and report whether context_window_tokens was explicitly set."""
    raw: dict[str, Any] = {}
    with _CTX_LOCK:
        ctx = _CTX
    if ctx is not None and hasattr(ctx, "get_config"):
        for key in (
            "context_window_tokens",
            "drift_threshold",
            "handoff_threshold",
            "hysteresis_margin",
            "auto_nudge",
        ):
            try:
                val = ctx.get_config(key, None)
                if val is not None:
                    raw[key] = val
            except Exception:
                continue
    return GovernorConfig.from_mapping(raw), ("context_window_tokens" in raw)


def _load_config() -> GovernorConfig:
    """Load and validate Governor configuration from bound PluginContext."""
    cfg, _ = _load_config_with_explicit()
    return cfg


def _effective_config_for_row(
    cfg: GovernorConfig,
    has_explicit_window: bool,
    row: Mapping[str, Any],
) -> GovernorConfig:
    """Adopt Hermes-reported model context_length when context_window_tokens is not explicitly set."""
    if has_explicit_window:
        return cfg
    observed_ctx = _safe_nonneg_int(row.get("context_length"), 0)
    if 1024 <= observed_ctx <= 4_000_000 and observed_ctx != cfg.context_window_tokens:
        return replace(cfg, context_window_tokens=observed_ctx)
    return cfg


def _resolve_hermes_home() -> Path:
    """Resolve HERMES_HOME via hermes_constants when available, with safe env/home fallback."""
    try:
        from hermes_constants import get_hermes_home

        return Path(get_hermes_home()).expanduser()
    except ImportError:
        pass
    raw = os.environ.get("HERMES_HOME", "").strip()
    return Path(raw).expanduser() if raw else Path.home() / ".hermes"


def _safe_mkdir(target: Path) -> Path:
    """Create directory under HERMES_HOME safely, tolerating import/call-time ImportError."""
    try:
        from hermes_constants import mkdir_under_hermes_home

        return Path(mkdir_under_hermes_home(target))
    except ImportError:
        pass
    target.mkdir(parents=True, exist_ok=True)
    if os.name == "posix" and not target.is_symlink():
        with suppress(OSError):
            os.chmod(target, 0o700)
    return target


def _data_dir() -> Path:
    """Resolve and safely create <HERMES_HOME>/plugin-data/autobot-governor."""
    home = _resolve_hermes_home()
    plugin_data_root = home / "plugin-data"
    target = plugin_data_root / PLUGIN_NAME
    if plugin_data_root.is_symlink() or target.is_symlink():
        raise PermissionError("plugin-data directory cannot be a symlink")
    if plugin_data_root.exists() and not plugin_data_root.is_dir():
        raise PermissionError("plugin-data path must be a directory")
    if target.exists() and not target.is_dir():
        raise PermissionError("plugin-data target must be a directory")
    _safe_mkdir(target)
    if plugin_data_root.is_symlink() or target.is_symlink():
        raise PermissionError("plugin-data directory cannot be a symlink")
    if not target.is_dir():
        raise PermissionError("plugin-data target must be a directory")
    try:
        resolved_home = home.resolve(strict=True)
        resolved_target = target.resolve(strict=True)
        resolved_target.relative_to(resolved_home)
    except (OSError, ValueError) as exc:
        raise PermissionError("plugin-data directory escapes HERMES_HOME") from exc
    return target


def _db_path() -> Path:
    data_dir = _data_dir()
    path = data_dir / DB_FILENAME
    for candidate in (
        path,
        data_dir / f"{DB_FILENAME}-wal",
        data_dir / f"{DB_FILENAME}-shm",
        data_dir / f"{DB_FILENAME}-journal",
    ):
        if candidate.is_symlink():
            raise PermissionError("governor database path cannot be a symlink")
    if path.exists() and path.is_dir():
        raise PermissionError("governor database path cannot be a directory")
    return path


def _existing_db_path() -> Path | None:
    """Return existing governor.db path without creating directories or files."""
    home = _resolve_hermes_home()
    plugin_data_root = home / "plugin-data"
    target = plugin_data_root / PLUGIN_NAME
    if plugin_data_root.is_symlink() or target.is_symlink():
        raise PermissionError("plugin-data directory cannot be a symlink")
    if plugin_data_root.exists() and not plugin_data_root.is_dir():
        raise PermissionError("plugin-data path must be a directory")
    if target.exists() and not target.is_dir():
        raise PermissionError("plugin-data target must be a directory")
    path = target / DB_FILENAME
    for candidate in (
        path,
        target / f"{DB_FILENAME}-wal",
        target / f"{DB_FILENAME}-shm",
        target / f"{DB_FILENAME}-journal",
    ):
        if candidate.is_symlink():
            raise PermissionError("governor database path cannot be a symlink")
    if path.exists() and path.is_dir():
        raise PermissionError("governor database path cannot be a directory")
    if not path.exists():
        return None
    try:
        resolved_home = home.resolve(strict=True)
        resolved_target = target.resolve(strict=True)
        resolved_target.relative_to(resolved_home)
    except (OSError, ValueError) as exc:
        raise PermissionError("plugin-data directory escapes HERMES_HOME") from exc
    return path


class _CorruptDatabaseError(sqlite3.DatabaseError):
    """Raised internally when SQLite PRAGMA integrity_check fails."""


def _is_corruption_error(exc: sqlite3.DatabaseError) -> bool:
    """Return True when a SQLite DatabaseError indicates file or page corruption."""
    if isinstance(exc, _CorruptDatabaseError):
        return True
    if type(exc) is sqlite3.DatabaseError:
        return True
    msg = str(exc).lower()
    return any(
        needle in msg
        for needle in (
            "not a database",
            "malformed",
            "corrupt",
            "file is encrypted",
            "disk image",
        )
    )


def _quarantine_corrupt_db(path: Path) -> Path | None:
    """Rename corrupt governor.db (plus optional -wal/-shm/-journal) to <name>.corrupt.<utc_timestamp>."""
    now_utc = datetime.now(timezone.utc)
    stamp = now_utc.strftime("%Y%m%dT%H%M%SZ")
    data_dir = path.parent
    primary_dest = data_dir / f"{path.name}.corrupt.{stamp}"
    if primary_dest.exists():
        stamp = now_utc.strftime("%Y%m%dT%H%M%S_%fZ")
        primary_dest = data_dir / f"{path.name}.corrupt.{stamp}"
        counter = 1
        while primary_dest.exists():
            primary_dest = data_dir / f"{path.name}.corrupt.{stamp}.{counter}"
            counter += 1
        if counter > 1:
            stamp = f"{stamp}.{counter - 1}"

    quarantined_primary: Path | None = None
    for suffix in ("", "-wal", "-shm", "-journal"):
        candidate = data_dir / f"{path.name}{suffix}"
        if candidate.is_symlink():
            raise PermissionError("governor database path cannot be a symlink")
        if not candidate.exists():
            continue
        if candidate.is_dir():
            raise PermissionError("governor database path cannot be a directory")
        dest = data_dir / f"{candidate.name}.corrupt.{stamp}"
        candidate.rename(dest)
        if suffix == "":
            quarantined_primary = dest
    return quarantined_primary


def _ensure_schema_migrations(conn: sqlite3.Connection) -> None:
    """Apply additive schema migrations for existing governor.db files."""
    cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(sessions);").fetchall()}
    if "context_length" not in cols:
        conn.execute("ALTER TABLE sessions ADD COLUMN context_length INTEGER NOT NULL DEFAULT 0;")


_SQLITE_HEADER_MAGIC = b"SQLite format 3\x00"


def _has_corrupt_header(path: Path) -> bool:
    """Return True if an existing non-empty DB file lacks the 16-byte SQLite header magic."""
    if not path.exists() or path.is_symlink() or path.is_dir():
        return False
    try:
        if path.stat().st_size == 0:
            return False
        with path.open("rb") as fh:
            head = fh.read(len(_SQLITE_HEADER_MAGIC))
        return head != _SQLITE_HEADER_MAGIC
    except OSError:
        return False


def _open_db(*, _allow_quarantine: bool = True) -> sqlite3.Connection:
    path = _db_path()
    if _allow_quarantine and _has_corrupt_header(path):
        _quarantine_corrupt_db(path)
        return _open_db(_allow_quarantine=False)
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(str(path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000;")
        integrity_row = conn.execute("PRAGMA integrity_check(1);").fetchone()
        if integrity_row is None or str(integrity_row[0]).strip().lower() != "ok":
            detail = str(integrity_row[0]) if integrity_row is not None else "no result"
            raise _CorruptDatabaseError(f"integrity_check failed: {detail}")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        mode_row = conn.execute("PRAGMA journal_mode;").fetchone()
        current_mode = str(mode_row[0]).lower() if mode_row else ""
        if current_mode != "wal":
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
            except sqlite3.OperationalError:
                with suppress(sqlite3.OperationalError):
                    conn.execute("PRAGMA journal_mode=DELETE;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.executescript(_SCHEMA_SQL)
        _ensure_schema_migrations(conn)
    except sqlite3.DatabaseError as exc:
        if conn is not None:
            with suppress(Exception):
                conn.close()
            conn = None
        if _allow_quarantine and _is_corruption_error(exc):
            _quarantine_corrupt_db(path)
            return _open_db(_allow_quarantine=False)
        raise
    except BaseException:
        if conn is not None:
            with suppress(Exception):
                conn.close()
        raise
    if os.name == "posix" and not path.is_symlink():
        with suppress(OSError):
            os.chmod(path, 0o600)
    return conn


def _open_db_readonly(path: Path) -> sqlite3.Connection:
    """Open an existing governor.db read-only without mutating schema or data."""
    uri = f"{path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA query_only=ON;")
    except BaseException:
        conn.close()
        raise
    return conn


def _safe_nonneg_int(raw: Any, default: int = 0, *, max_val: int = MAX_SQLITE_INT) -> int:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        if isinstance(raw, float) and not math.isfinite(raw):
            return default
        val = int(raw)
        if val < 0:
            return default
        return min(val, max_val)
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_nonneg_float(raw: Any, default: float = 0.0, *, max_val: float = 1e12) -> float:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = float(raw)
        if not math.isfinite(val) or val < 0.0:
            return default
        return round(min(val, max_val), 2)
    except (TypeError, ValueError):
        return default


def _validate_session_id(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > MAX_SESSION_ID_LEN:
        return None
    if _RE_CTRL_CHARS.search(cleaned):
        return None
    return cleaned


def _resolve_hook_session_id(kwargs: Mapping[str, Any]) -> str:
    for key in ("session_id", "session_key", "task_id"):
        candidate = _validate_session_id(kwargs.get(key))
        if candidate:
            return candidate
    return "default"


def _json_load_list(raw: str) -> list[Any]:
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def _json_load_dict(raw: str) -> dict[str, int]:
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            return {}
        out: dict[str, int] = {}
        for k, v in parsed.items():
            if isinstance(k, str) and k.strip():
                out[k] = _safe_nonneg_int(v, 0)
        return out
    except Exception:
        return {}


def _cap_tool_counters(
    counts: dict[str, int],
    errors: dict[str, int],
    *,
    limit: int | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    """Bound per-session tool count/error histograms so dynamic tool names cannot bloat DB rows."""
    cap = MAX_DISTINCT_TOOLS_PER_SESSION if limit is None else limit
    if len(counts) <= cap and len(errors) <= cap:
        return counts, errors

    keep_slots = max(1, cap - 1)
    ranked = sorted(
        [(k, v) for k, v in counts.items() if k != "_other"],
        key=lambda kv: (-kv[1], kv[0]),
    )
    kept_keys = {k for k, _ in ranked[:keep_slots]}

    bounded_counts: dict[str, int] = {}
    other_calls = counts.get("_other", 0)
    for k, v in counts.items():
        if k == "_other":
            continue
        if k in kept_keys:
            bounded_counts[k] = v
        else:
            other_calls += v
    if other_calls > 0:
        bounded_counts["_other"] = min(other_calls, MAX_SQLITE_INT)

    bounded_errors: dict[str, int] = {}
    other_errs = errors.get("_other", 0)
    for k, v in errors.items():
        if k == "_other":
            continue
        if k in kept_keys and len(bounded_errors) < keep_slots:
            bounded_errors[k] = v
        else:
            other_errs += v
    if other_errs > 0:
        bounded_errors["_other"] = min(other_errs, MAX_SQLITE_INT)

    return bounded_counts, bounded_errors


def _prune_sessions(conn: sqlite3.Connection, *, keep_session_id: str) -> None:
    """Enforce bounded session table size (MAX_SESSIONS_RETAINED) and purge orphan transitions."""
    total_row = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()
    total = int(total_row[0]) if total_row else 0
    if total <= MAX_SESSIONS_RETAINED:
        return
    keep_limit = max(1, MAX_SESSIONS_RETAINED - 1)
    conn.execute(
        """
        DELETE FROM sessions
        WHERE session_id != ?
          AND session_id NOT IN (
              SELECT session_id FROM sessions
              WHERE session_id != ?
              ORDER BY CASE WHEN status = 'active' THEN 0 ELSE 1 END, updated_at DESC
              LIMIT ?
          )
        """,
        (keep_session_id, keep_session_id, keep_limit),
    )
    conn.execute(
        "DELETE FROM transitions WHERE session_id NOT IN (SELECT session_id FROM sessions)"
    )


def _ensure_session_row(
    conn: sqlite3.Connection,
    session_id: str,
    *,
    model: str = "",
    platform: str = "",
    reset_if_exists: bool = False,
) -> dict[str, Any]:
    now = _now_iso()
    clean_model = _sanitize_single_line(str(model or ""), 120)
    clean_platform = _sanitize_single_line(str(platform or ""), 64)

    if reset_if_exists:
        conn.execute(
            """
            INSERT INTO sessions (
                session_id, status, state, model, platform, started_at, updated_at, ended_at
            ) VALUES (?, 'active', 'CALM', ?, ?, ?, ?, NULL)
            ON CONFLICT(session_id) DO UPDATE SET
                status = 'active',
                state = 'CALM',
                composite_score = 0.0,
                context_pressure = 0.0,
                focus_entropy = 0.0,
                tool_churn = 0.0,
                error_streak_score = 0.0,
                compaction_burn = 0.0,
                approx_input_tokens = 0,
                context_length = 0,
                max_tokens = 0,
                total_input_tokens = 0,
                total_output_tokens = 0,
                api_call_count = 0,
                token_burn_velocity = 0.0,
                compaction_count = 0,
                compaction_tokens_dropped = 0,
                last_compaction_before = 0,
                last_compaction_after = 0,
                tool_call_count = 0,
                tool_error_count = 0,
                consecutive_errors = 0,
                max_consecutive_errors = 0,
                recent_tools_json = '[]',
                tool_counts_json = '{}',
                tool_errors_json = '{}',
                recent_token_samples_json = '[]',
                model = CASE WHEN excluded.model != '' THEN excluded.model ELSE sessions.model END,
                platform = CASE WHEN excluded.platform != '' THEN excluded.platform ELSE sessions.platform END,
                last_end_reason = '',
                nudge_count = 0,
                started_at = excluded.started_at,
                updated_at = excluded.updated_at,
                ended_at = NULL
            """,
            (session_id, clean_model, clean_platform, now, now),
        )
    else:
        conn.execute(
            """
            INSERT OR IGNORE INTO sessions (
                session_id, status, state, model, platform, started_at, updated_at, ended_at
            ) VALUES (?, 'active', 'CALM', ?, ?, ?, ?, NULL)
            """,
            (session_id, clean_model, clean_platform, now, now),
        )
        if clean_model or clean_platform:
            conn.execute(
                """
                UPDATE sessions
                SET model = CASE WHEN ? != '' THEN ? ELSE model END,
                    platform = CASE WHEN ? != '' THEN ? ELSE platform END
                WHERE session_id = ?
                """,
                (clean_model, clean_model, clean_platform, clean_platform, session_id),
            )

    _prune_sessions(conn, keep_session_id=session_id)
    row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
    assert row is not None
    return dict(row)


def _record_transition_if_changed(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    prev_state: str,
    new_state: str,
    axes: GovernorAxes,
    trigger_hook: str,
    now: str,
) -> None:
    if prev_state == new_state:
        return
    conn.execute(
        """
        INSERT INTO transitions (
            session_id, from_state, to_state, composite_score,
            context_pressure, focus_entropy, tool_churn, error_streak_score,
            compaction_burn, trigger_hook, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            session_id,
            prev_state,
            new_state,
            axes.composite_score,
            axes.context_pressure,
            axes.focus_entropy,
            axes.tool_churn,
            axes.error_streak_score,
            axes.compaction_burn,
            trigger_hook,
            now,
        ),
    )
    conn.execute(
        """
        DELETE FROM transitions
        WHERE id NOT IN (
            SELECT id FROM transitions ORDER BY id DESC LIMIT ?
        )
        """,
        (MAX_TRANSITIONS_RETAINED,),
    )


def _recompute_and_persist(
    conn: sqlite3.Connection,
    row: dict[str, Any],
    *,
    config: GovernorConfig,
    trigger_hook: str,
    status_override: str | None = None,
    ended_at: Any = _UNSET,
    last_end_reason: str | None = None,
) -> tuple[GovernorAxes, str]:
    recent_tools = _json_load_list(row.get("recent_tools_json", "[]"))
    tool_names = [
        str(entry.get("name", ""))
        for entry in recent_tools
        if isinstance(entry, dict) and entry.get("name")
    ]
    axes = evaluate_axes(
        approx_input_tokens=int(row.get("approx_input_tokens", 0)),
        recent_tool_names=tool_names,
        consecutive_errors=int(row.get("consecutive_errors", 0)),
        compaction_count=int(row.get("compaction_count", 0)),
        compaction_tokens_dropped=int(row.get("compaction_tokens_dropped", 0)),
        config=config,
    )
    prev_state = str(row.get("state", "CALM"))
    new_state = schmitt_next_state(prev_state, axes.composite_score, config)
    now = _now_iso()

    final_status = status_override if status_override is not None else str(row.get("status", "active"))
    final_ended_at = row.get("ended_at") if ended_at is _UNSET else ended_at
    final_reason = (
        last_end_reason if last_end_reason is not None else str(row.get("last_end_reason", ""))
    )

    conn.execute(
        """
        UPDATE sessions SET
            status = ?,
            state = ?,
            composite_score = ?,
            context_pressure = ?,
            focus_entropy = ?,
            tool_churn = ?,
            error_streak_score = ?,
            compaction_burn = ?,
            approx_input_tokens = ?,
            context_length = ?,
            max_tokens = ?,
            total_input_tokens = ?,
            total_output_tokens = ?,
            api_call_count = ?,
            token_burn_velocity = ?,
            compaction_count = ?,
            compaction_tokens_dropped = ?,
            last_compaction_before = ?,
            last_compaction_after = ?,
            tool_call_count = ?,
            tool_error_count = ?,
            consecutive_errors = ?,
            max_consecutive_errors = ?,
            recent_tools_json = ?,
            tool_counts_json = ?,
            tool_errors_json = ?,
            recent_token_samples_json = ?,
            last_end_reason = ?,
            nudge_count = ?,
            updated_at = ?,
            ended_at = ?
        WHERE session_id = ?
        """,
        (
            final_status,
            new_state,
            axes.composite_score,
            axes.context_pressure,
            axes.focus_entropy,
            axes.tool_churn,
            axes.error_streak_score,
            axes.compaction_burn,
            int(row.get("approx_input_tokens", 0)),
            int(row.get("context_length", 0)),
            int(row.get("max_tokens", 0)),
            int(row.get("total_input_tokens", 0)),
            int(row.get("total_output_tokens", 0)),
            int(row.get("api_call_count", 0)),
            float(row.get("token_burn_velocity", 0.0)),
            int(row.get("compaction_count", 0)),
            int(row.get("compaction_tokens_dropped", 0)),
            int(row.get("last_compaction_before", 0)),
            int(row.get("last_compaction_after", 0)),
            int(row.get("tool_call_count", 0)),
            int(row.get("tool_error_count", 0)),
            int(row.get("consecutive_errors", 0)),
            int(row.get("max_consecutive_errors", 0)),
            row.get("recent_tools_json", "[]"),
            row.get("tool_counts_json", "{}"),
            row.get("tool_errors_json", "{}"),
            row.get("recent_token_samples_json", "[]"),
            final_reason,
            int(row.get("nudge_count", 0)),
            now,
            final_ended_at,
            row["session_id"],
        ),
    )
    _record_transition_if_changed(
        conn,
        session_id=row["session_id"],
        prev_state=prev_state,
        new_state=new_state,
        axes=axes,
        trigger_hook=trigger_hook,
        now=now,
    )
    return axes, new_state


def _detect_tool_outcome(kwargs: Mapping[str, Any]) -> tuple[bool, str]:
    """Classify post_tool_call success/error from status, error fields, or JSON/text result."""
    status = str(kwargs.get("status") or "").strip().lower()
    error_type = str(kwargs.get("error_type") or "").strip()
    error_message = str(kwargs.get("error_message") or "").strip()

    if status in {"error", "failed", "failure", "blocked", "cancelled", "canceled", "timeout"}:
        hint = error_message or error_type or f"status={status}"
        return False, _sanitize_single_line(hint, MAX_ERROR_HINT_LEN)

    if error_type or error_message:
        hint = f"{error_type}: {error_message}".strip(": ")
        return False, _sanitize_single_line(hint, MAX_ERROR_HINT_LEN)

    # Trust Hermes's explicit success classification (avoids false positives when read_file
    # returns source code that happens to contain '"ok": false' or 'Error:').
    if status in {"ok", "success"}:
        return True, ""

    result = kwargs.get("result")
    parsed_dict: Mapping[str, Any] | None = None
    if isinstance(result, Mapping):
        parsed_dict = result
    elif isinstance(result, str):
        sample = result[:MAX_RESULT_INSPECT_CHARS]
        stripped = sample.strip()
        if (
            len(result) <= MAX_RESULT_INSPECT_CHARS
            and stripped.startswith("{")
            and stripped.endswith("}")
        ):
            try:
                loaded = json.loads(stripped)
                if isinstance(loaded, Mapping):
                    parsed_dict = loaded
            except Exception:
                parsed_dict = None
        if parsed_dict is None:
            head = stripped[:512].lower()
            is_json_false = (
                len(stripped) <= 4096
                and stripped.startswith("{")
                and ('"ok": false' in stripped.lower() or '"ok":false' in stripped.lower())
            )
            if (
                head.startswith("error:")
                or head.startswith("[error]")
                or head.startswith("traceback (most recent call last):")
                or is_json_false
            ):
                first_line = stripped.splitlines()[0] if stripped else "tool error"
                return False, _sanitize_single_line(first_line, MAX_ERROR_HINT_LEN)

    if parsed_dict is not None:
        if parsed_dict.get("ok") is False or parsed_dict.get("success") is False:
            err_obj = parsed_dict.get("error")
            if isinstance(err_obj, Mapping):
                msg = str(err_obj.get("message") or err_obj.get("code") or "ok=false")
            elif err_obj:
                msg = str(err_obj)
            else:
                msg = "ok=false"
            return False, _sanitize_single_line(msg, MAX_ERROR_HINT_LEN)
        if parsed_dict.get("error"):
            err_obj = parsed_dict.get("error")
            if isinstance(err_obj, Mapping):
                msg = str(err_obj.get("message") or err_obj.get("code") or "error")
            else:
                msg = str(err_obj)
            return False, _sanitize_single_line(msg, MAX_ERROR_HINT_LEN)

    return True, ""


def _usage_field(usage: Any, *names: str) -> int:
    for name in names:
        raw = usage.get(name) if isinstance(usage, Mapping) else getattr(usage, name, None)
        if raw is not None:
            val = _safe_nonneg_int(raw, -1)
            if val >= 0:
                return val
    return 0


def _extract_usage_tokens(usage: Any) -> tuple[int, int]:
    """Extract prompt-cache-aware (total_prompt_tokens, output_tokens) from usage payloads.

    Hermes `post_api_request` emits `CanonicalUsage` dicts where `input_tokens` holds
    uncached input tokens only and `prompt_tokens = input_tokens + cache_read_tokens +
    cache_write_tokens`. Taking `max(prompt_tokens, input_tokens + cache_read + cache_write)`
    accurately tracks total context utilization across Anthropic, OpenAI, and Gemini without
    double-counting cached tokens.
    """
    if usage is None:
        return 0, 0
    prompt_toks = _usage_field(usage, "prompt_tokens")
    raw_in = _usage_field(usage, "input_tokens")
    cache_read = _usage_field(
        usage,
        "cache_read_tokens",
        "cache_read_input_tokens",
        "cached_input_tokens",
        "cached_tokens",
    )
    cache_write = _usage_field(
        usage,
        "cache_write_tokens",
        "cache_creation_input_tokens",
    )
    summed_in = min(raw_in + cache_read + cache_write, MAX_SQLITE_INT)
    total_in = max(prompt_toks, summed_in)
    out = _usage_field(usage, "output_tokens", "completion_tokens")
    return total_in, out


# ── Lifecycle Hooks (all fail-open, accept **kwargs, never block) ──────────


def on_session_start(**kwargs: Any) -> None:
    """Initialize or reset the live session row in SQLite WAL."""
    try:
        session_id = _resolve_hook_session_id(kwargs)
        model = str(kwargs.get("model") or "")
        platform = str(kwargs.get("platform") or "")
        with _DB_LOCK:
            with closing(_open_db()) as conn:
                _ensure_session_row(
                    conn,
                    session_id,
                    model=model,
                    platform=platform,
                    reset_if_exists=True,
                )
                conn.commit()
    except Exception:
        return None


def post_tool_call(**kwargs: Any) -> None:
    """Record tool outcome, duration, rolling histogram, and consecutive error streak."""
    try:
        session_id = _resolve_hook_session_id(kwargs)
        raw_name = kwargs.get("tool_name") or kwargs.get("name") or "unknown"
        tool_name = _sanitize_single_line(str(raw_name), 100) or "unknown"
        duration_ms = _safe_nonneg_float(kwargs.get("duration_ms"), 0.0)
        ok, error_hint = _detect_tool_outcome(kwargs)
        cfg, has_explicit_window = _load_config_with_explicit()

        with _DB_LOCK:
            with closing(_open_db()) as conn:
                row = _ensure_session_row(conn, session_id)
                eff_cfg = _effective_config_for_row(cfg, has_explicit_window, row)
                recent = _json_load_list(row["recent_tools_json"])
                counts = _json_load_dict(row["tool_counts_json"])
                errors = _json_load_dict(row["tool_errors_json"])

                recent.append(
                    {
                        "name": tool_name,
                        "ok": ok,
                        "duration_ms": duration_ms,
                        "ts": _now_iso(),
                        "error_hint": error_hint,
                    }
                )
                if len(recent) > MAX_RECENT_TOOLS:
                    recent = recent[-MAX_RECENT_TOOLS:]

                counts[tool_name] = min(counts.get(tool_name, 0) + 1, MAX_SQLITE_INT)
                row["tool_call_count"] = min(int(row["tool_call_count"]) + 1, MAX_SQLITE_INT)
                if ok:
                    row["consecutive_errors"] = 0
                else:
                    errors[tool_name] = min(errors.get(tool_name, 0) + 1, MAX_SQLITE_INT)
                    row["tool_error_count"] = min(int(row["tool_error_count"]) + 1, MAX_SQLITE_INT)
                    row["consecutive_errors"] = min(
                        int(row["consecutive_errors"]) + 1, MAX_SQLITE_INT
                    )
                    if row["consecutive_errors"] > int(row["max_consecutive_errors"]):
                        row["max_consecutive_errors"] = row["consecutive_errors"]

                counts, errors = _cap_tool_counters(counts, errors)
                row["recent_tools_json"] = json.dumps(recent, ensure_ascii=False)
                row["tool_counts_json"] = json.dumps(counts, ensure_ascii=False)
                row["tool_errors_json"] = json.dumps(errors, ensure_ascii=False)
                _recompute_and_persist(
                    conn,
                    row,
                    config=eff_cfg,
                    trigger_hook="post_tool_call",
                    status_override="active",
                    ended_at=None,
                )
                conn.commit()
    except Exception:
        return None


def post_api_request(**kwargs: Any) -> None:
    """Update token counters, context_length, API call count, usage totals, and burn velocity."""
    try:
        session_id = _resolve_hook_session_id(kwargs)
        model = str(kwargs.get("model") or kwargs.get("response_model") or "")
        platform = str(kwargs.get("platform") or "")
        approx_in = _safe_nonneg_int(kwargs.get("approx_input_tokens"), 0)
        max_toks = _safe_nonneg_int(kwargs.get("max_tokens"), 0)
        ctx_len = _safe_nonneg_int(kwargs.get("context_length"), 0, max_val=4_000_000)
        explicit_api_count = _safe_nonneg_int(kwargs.get("api_call_count"), 0)
        usage_in, usage_out = _extract_usage_tokens(kwargs.get("usage"))
        cfg, has_explicit_window = _load_config_with_explicit()

        with _DB_LOCK:
            with closing(_open_db()) as conn:
                row = _ensure_session_row(conn, session_id, model=model, platform=platform)
                if 1024 <= ctx_len <= 4_000_000:
                    row["context_length"] = ctx_len
                eff_cfg = _effective_config_for_row(cfg, has_explicit_window, row)

                prev_input = int(row["approx_input_tokens"])
                observed_input = approx_in if approx_in > 0 else usage_in
                if observed_input > 0:
                    row["approx_input_tokens"] = observed_input

                if max_toks > 0:
                    row["max_tokens"] = max_toks

                next_api_count = min(int(row["api_call_count"]) + 1, MAX_SQLITE_INT)
                if explicit_api_count > next_api_count:
                    next_api_count = explicit_api_count
                row["api_call_count"] = next_api_count

                add_in = usage_in if usage_in > 0 else approx_in
                row["total_input_tokens"] = min(
                    int(row["total_input_tokens"]) + add_in, MAX_SQLITE_INT
                )
                row["total_output_tokens"] = min(
                    int(row["total_output_tokens"]) + usage_out, MAX_SQLITE_INT
                )

                # Rolling token-burn velocity (average positive input-token growth per API call)
                samples = _json_load_list(row["recent_token_samples_json"])
                if observed_input > 0:
                    delta = max(0, observed_input - prev_input)
                    samples.append({"ts": _now_iso(), "tokens": observed_input, "delta": delta})
                    if len(samples) > MAX_TOKEN_SAMPLES:
                        samples = samples[-MAX_TOKEN_SAMPLES:]
                    recent_deltas = [
                        _safe_nonneg_int(s.get("delta"), 0)
                        for s in samples[-10:]
                        if isinstance(s, dict)
                    ]
                    if recent_deltas:
                        row["token_burn_velocity"] = round(
                            sum(recent_deltas) / float(len(recent_deltas)), 1
                        )
                row["recent_token_samples_json"] = json.dumps(samples, ensure_ascii=False)

                _recompute_and_persist(
                    conn,
                    row,
                    config=eff_cfg,
                    trigger_hook="post_api_request",
                    status_override="active",
                    ended_at=None,
                )
                conn.commit()
    except Exception:
        return None


def post_compaction(**kwargs: Any) -> None:
    """Increment compaction count, carry over rotated session history, and update token pressure."""
    try:
        session_id = _resolve_hook_session_id(kwargs)
        old_session_id = _validate_session_id(kwargs.get("old_session_id"))
        before_tokens = _safe_nonneg_int(kwargs.get("before_tokens"), 0)
        after_tokens = _safe_nonneg_int(kwargs.get("after_tokens"), 0)
        cfg, has_explicit_window = _load_config_with_explicit()

        with _DB_LOCK:
            with closing(_open_db()) as conn:
                existing_new = conn.execute(
                    "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
                ).fetchone()
                old_row: dict[str, Any] | None = None
                if old_session_id and old_session_id != session_id:
                    fetched = conn.execute(
                        "SELECT * FROM sessions WHERE session_id = ?", (old_session_id,)
                    ).fetchone()
                    if fetched is not None:
                        old_row = dict(fetched)

                row = _ensure_session_row(
                    conn,
                    session_id,
                    model=str(old_row.get("model") or "") if old_row else "",
                    platform=str(old_row.get("platform") or "") if old_row else "",
                )
                if old_row is not None:
                    now = _now_iso()
                    if existing_new is None:
                        row["compaction_count"] = int(old_row.get("compaction_count", 0))
                        row["compaction_tokens_dropped"] = int(
                            old_row.get("compaction_tokens_dropped", 0)
                        )
                        row["context_length"] = int(old_row.get("context_length", 0))
                    conn.execute(
                        """
                        UPDATE sessions
                        SET status = 'ended', last_end_reason = 'compaction_rotated',
                            ended_at = ?, updated_at = ?
                        WHERE session_id = ?
                        """,
                        (now, now, old_session_id),
                    )

                eff_cfg = _effective_config_for_row(cfg, has_explicit_window, row)
                row["compaction_count"] = min(int(row["compaction_count"]) + 1, MAX_SQLITE_INT)
                dropped = max(0, before_tokens - after_tokens) if before_tokens > 0 else 0
                row["compaction_tokens_dropped"] = min(
                    int(row["compaction_tokens_dropped"]) + dropped, MAX_SQLITE_INT
                )
                row["last_compaction_before"] = before_tokens
                row["last_compaction_after"] = after_tokens
                if after_tokens > 0:
                    row["approx_input_tokens"] = after_tokens
                _recompute_and_persist(
                    conn,
                    row,
                    config=eff_cfg,
                    trigger_hook="post_compaction",
                    status_override="active",
                    ended_at=None,
                )
                conn.commit()
    except Exception:
        return None


def pre_llm_call(**kwargs: Any) -> dict[str, str] | None:
    """Evaluate 5-axis telemetry + Schmitt-trigger state; optionally emit opt-in nudge."""
    try:
        session_id = _resolve_hook_session_id(kwargs)
        model = str(kwargs.get("model") or "")
        platform = str(kwargs.get("platform") or "")
        cfg, has_explicit_window = _load_config_with_explicit()

        with _DB_LOCK:
            with closing(_open_db()) as conn:
                row = _ensure_session_row(conn, session_id, model=model, platform=platform)
                eff_cfg = _effective_config_for_row(cfg, has_explicit_window, row)
                axes, state = _recompute_and_persist(
                    conn,
                    row,
                    config=eff_cfg,
                    trigger_hook="pre_llm_call",
                    status_override="active",
                    ended_at=None,
                )
                nudge_payload: dict[str, str] | None = None
                if eff_cfg.auto_nudge and state in {"DRIFTING", "HANDOFF_READY"}:
                    conn.execute(
                        "UPDATE sessions SET nudge_count = nudge_count + 1 WHERE session_id = ?",
                        (session_id,),
                    )
                    nudge_text = format_nudge_context(
                        state=state,
                        axes=axes,
                        consecutive_errors=int(row.get("consecutive_errors", 0)),
                        compaction_count=int(row.get("compaction_count", 0)),
                    )
                    nudge_payload = {"context": nudge_text}
                conn.commit()
                return nudge_payload
    except Exception:
        return None


def on_session_end(**kwargs: Any) -> None:
    """Record final turn/session state, status='ended', end reason, and UTC timestamp."""
    try:
        session_id = _resolve_hook_session_id(kwargs)
        model = str(kwargs.get("model") or "")
        platform = str(kwargs.get("platform") or "")
        raw_reason = kwargs.get("reason") or kwargs.get("turn_exit_reason")
        if raw_reason is None or not str(raw_reason).strip():
            if kwargs.get("interrupted"):
                raw_reason = "interrupted"
            elif kwargs.get("failed"):
                raw_reason = "failed"
            elif kwargs.get("completed") is True:
                raw_reason = "completed"
            else:
                raw_reason = "ended"
        clean_reason = _sanitize_single_line(str(raw_reason), 120) or "ended"
        cfg, has_explicit_window = _load_config_with_explicit()
        now = _now_iso()

        with _DB_LOCK:
            with closing(_open_db()) as conn:
                row = _ensure_session_row(conn, session_id, model=model, platform=platform)
                eff_cfg = _effective_config_for_row(cfg, has_explicit_window, row)
                _recompute_and_persist(
                    conn,
                    row,
                    config=eff_cfg,
                    trigger_hook="on_session_end",
                    status_override="ended",
                    ended_at=now,
                    last_end_reason=clean_reason,
                )
                conn.commit()
    except Exception:
        return None


# ── Query Helpers ──────────────────────────────────────────────────────────


def _fetch_target_session(
    conn: sqlite3.Connection,
    session_id: str | None,
) -> dict[str, Any] | None:
    if session_id is not None:
        row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        return dict(row) if row is not None else None
    row = conn.execute(
        """
        SELECT * FROM sessions
        ORDER BY CASE WHEN status = 'active' THEN 0 ELSE 1 END, updated_at DESC
        LIMIT 1
        """
    ).fetchone()
    return dict(row) if row is not None else None


def _evaluate_row_axes(row: Mapping[str, Any], cfg: GovernorConfig) -> GovernorAxes:
    recent_tools = _json_load_list(str(row.get("recent_tools_json", "[]")))
    tool_names = [
        str(entry.get("name", ""))
        for entry in recent_tools
        if isinstance(entry, dict) and entry.get("name")
    ]
    return evaluate_axes(
        approx_input_tokens=int(row["approx_input_tokens"]),
        recent_tool_names=tool_names,
        consecutive_errors=int(row["consecutive_errors"]),
        compaction_count=int(row["compaction_count"]),
        compaction_tokens_dropped=int(row["compaction_tokens_dropped"]),
        config=cfg,
    )


def _zero_axis_deltas() -> dict[str, float]:
    return {
        "context_pressure": 0.0,
        "focus_entropy": 0.0,
        "tool_churn": 0.0,
        "error_streak_score": 0.0,
        "compaction_burn": 0.0,
        "composite_score": 0.0,
    }


def _compute_axis_deltas(
    curr_axes: Mapping[str, float],
    curr_composite: float,
    base_axes: Mapping[str, float],
    base_composite: float,
) -> dict[str, float]:
    return {
        "context_pressure": round(
            float(curr_axes["context_pressure"]) - float(base_axes["context_pressure"]), 4
        ),
        "focus_entropy": round(
            float(curr_axes["focus_entropy"]) - float(base_axes["focus_entropy"]), 4
        ),
        "tool_churn": round(float(curr_axes["tool_churn"]) - float(base_axes["tool_churn"]), 4),
        "error_streak_score": round(
            float(curr_axes["error_streak_score"]) - float(base_axes["error_streak_score"]), 4
        ),
        "compaction_burn": round(
            float(curr_axes["compaction_burn"]) - float(base_axes["compaction_burn"]), 4
        ),
        "composite_score": round(float(curr_composite) - float(base_composite), 4),
    }


def _build_trajectory_payload(
    conn: sqlite3.Connection | None,
    session_id: str | None,
    axes: GovernorAxes,
    *,
    limit: int = MAX_TRAJECTORY_TRANSITIONS,
) -> dict[str, Any]:
    zero_axes_map = {
        "context_pressure": 0.0,
        "focus_entropy": 0.0,
        "tool_churn": 0.0,
        "error_streak_score": 0.0,
        "compaction_burn": 0.0,
    }
    if conn is None or session_id is None:
        return {
            "transition_count": 0,
            "transitions": [],
            "axis_deltas": _zero_axis_deltas(),
            "baseline_source": "none",
            "baseline_state": None,
            "baseline_at": None,
        }

    has_table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='transitions'"
    ).fetchone()
    if has_table is None:
        raw_rows: list[Any] = []
    else:
        raw_rows = conn.execute(
            "SELECT * FROM transitions WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit + 1),
        ).fetchall()

    chron = [dict(r) for r in reversed(raw_rows)]
    predecessor: dict[str, Any] | None = None
    if len(chron) > limit:
        predecessor = chron[0]
        chron = chron[1:]

    prev_axes = (
        {
            "context_pressure": float(predecessor["context_pressure"]),
            "focus_entropy": float(predecessor["focus_entropy"]),
            "tool_churn": float(predecessor["tool_churn"]),
            "error_streak_score": float(predecessor["error_streak_score"]),
            "compaction_burn": float(predecessor["compaction_burn"]),
        }
        if predecessor is not None
        else zero_axes_map
    )
    prev_composite = float(predecessor["composite_score"]) if predecessor is not None else 0.0

    transitions: list[dict[str, Any]] = []
    for tr in chron:
        tr_axes = {
            "context_pressure": float(tr["context_pressure"]),
            "focus_entropy": float(tr["focus_entropy"]),
            "tool_churn": float(tr["tool_churn"]),
            "error_streak_score": float(tr["error_streak_score"]),
            "compaction_burn": float(tr["compaction_burn"]),
        }
        tr_comp = float(tr["composite_score"])
        step_deltas = _compute_axis_deltas(tr_axes, tr_comp, prev_axes, prev_composite)
        transitions.append(
            {
                "id": tr["id"],
                "from_state": tr["from_state"],
                "to_state": tr["to_state"],
                "composite_score": tr_comp,
                "axes": tr_axes,
                "deltas": step_deltas,
                "trigger_hook": tr["trigger_hook"],
                "created_at": tr["created_at"],
            }
        )
        prev_axes = tr_axes
        prev_composite = tr_comp

    curr_axes_map = axes.to_dict()
    if len(transitions) >= 2:
        earliest = transitions[0]
        axis_deltas = _compute_axis_deltas(
            curr_axes_map,
            axes.composite_score,
            earliest["axes"],
            earliest["composite_score"],
        )
        baseline_source = "earliest_recent_transition"
        baseline_state: str | None = str(earliest["to_state"])
        baseline_at: str | None = str(earliest["created_at"])
    else:
        axis_deltas = _compute_axis_deltas(
            curr_axes_map,
            axes.composite_score,
            zero_axes_map,
            0.0,
        )
        baseline_source = "session_start"
        baseline_state = "CALM"
        baseline_at = None

    return {
        "transition_count": len(transitions),
        "transitions": transitions,
        "axis_deltas": axis_deltas,
        "baseline_source": baseline_source,
        "baseline_state": baseline_state,
        "baseline_at": baseline_at,
    }


def _build_idle_status_payload(
    cfg: GovernorConfig,
    *,
    include_trajectory: bool = False,
) -> dict[str, Any]:
    zero_axes = GovernorAxes(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    payload: dict[str, Any] = {
        "has_session": False,
        "session_id": None,
        "status": "idle",
        "state": "CALM",
        "composite_score": 0.0,
        "axes": zero_axes.to_dict(),
        "tokens": {
            "approx_input_tokens": 0,
            "context_window_tokens": cfg.context_window_tokens,
            "utilization_pct": 0.0,
            "max_tokens": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "api_call_count": 0,
            "token_burn_velocity": 0.0,
            "estimated_calls_remaining": None,
        },
        "tools": {
            "total_calls": 0,
            "error_calls": 0,
            "consecutive_errors": 0,
            "max_consecutive_errors": 0,
        },
        "compactions": {
            "count": 0,
            "tokens_dropped": 0,
            "last_before_tokens": 0,
            "last_after_tokens": 0,
        },
        "thresholds": cfg.to_dict(),
        "nudge_count": 0,
        "guidance": (
            "No tracked sessions yet. Telemetry populates automatically via "
            "Hermes lifecycle hooks."
        ),
    }
    if include_trajectory:
        payload["trajectory"] = _build_trajectory_payload(None, None, zero_axes)
    return payload


def _build_status_payload(
    row: dict[str, Any],
    cfg: GovernorConfig,
    *,
    axes: GovernorAxes | None = None,
) -> dict[str, Any]:
    eval_axes = axes if axes is not None else _evaluate_row_axes(row, cfg)
    state = str(row["state"])
    approx_tokens = int(row["approx_input_tokens"])
    velocity = float(row["token_burn_velocity"])
    remaining_tokens = max(0, cfg.context_window_tokens - approx_tokens)
    est_calls: int | None = None
    if velocity > 0.0:
        est_calls = int(remaining_tokens // velocity)

    return {
        "has_session": True,
        "session_id": _redact_text(row["session_id"]),
        "status": row["status"],
        "state": state,
        "composite_score": eval_axes.composite_score,
        "axes": eval_axes.to_dict(),
        "tokens": {
            "approx_input_tokens": approx_tokens,
            "context_window_tokens": cfg.context_window_tokens,
            "utilization_pct": round(eval_axes.context_pressure * 100.0, 2),
            "max_tokens": int(row["max_tokens"]),
            "total_input_tokens": int(row["total_input_tokens"]),
            "total_output_tokens": int(row["total_output_tokens"]),
            "api_call_count": int(row["api_call_count"]),
            "token_burn_velocity": velocity,
            "estimated_calls_remaining": est_calls,
        },
        "tools": {
            "total_calls": int(row["tool_call_count"]),
            "error_calls": int(row["tool_error_count"]),
            "consecutive_errors": int(row["consecutive_errors"]),
            "max_consecutive_errors": int(row["max_consecutive_errors"]),
        },
        "compactions": {
            "count": int(row["compaction_count"]),
            "tokens_dropped": int(row["compaction_tokens_dropped"]),
            "last_before_tokens": int(row["last_compaction_before"]),
            "last_after_tokens": int(row["last_compaction_after"]),
        },
        "thresholds": cfg.to_dict(),
        "nudge_count": int(row["nudge_count"]),
        "model": _redact_text(str(row.get("model") or "")),
        "platform": _redact_text(str(row.get("platform") or "")),
        "last_end_reason": _redact_text(str(row.get("last_end_reason") or "")),
        "guidance": guidance_for_state(state, eval_axes),
        "started_at": row["started_at"],
        "updated_at": row["updated_at"],
        "ended_at": row["ended_at"],
    }


def _build_handoff_data(
    row: dict[str, Any],
    cfg: GovernorConfig,
    *,
    goal: str = "",
    open_items: list[str] | None = None,
    top_tools_limit: int = 8,
    output_format: str = "both",
) -> dict[str, Any]:
    status_info = _build_status_payload(row, cfg)
    counts = _json_load_dict(row.get("tool_counts_json", "{}"))
    errors = _json_load_dict(row.get("tool_errors_json", "{}"))
    recent_tools = _json_load_list(row.get("recent_tools_json", "[]"))

    latest_hint_by_tool: dict[str, str] = {}
    for entry in recent_tools:
        if isinstance(entry, dict) and not entry.get("ok") and entry.get("name"):
            hint = _sanitize_single_line(str(entry.get("error_hint") or ""), MAX_ERROR_HINT_LEN)
            if hint:
                latest_hint_by_tool[str(entry["name"])] = hint

    sorted_tools = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top_tools_limit]
    top_tools: list[dict[str, Any]] = []
    for name, call_count in sorted_tools:
        err_count = errors.get(name, 0)
        err_rate = round(err_count / float(call_count), 4) if call_count > 0 else 0.0
        top_tools.append(
            {
                "tool": _sanitize_single_line(name, 100),
                "calls": call_count,
                "errors": err_count,
                "error_rate": err_rate,
            }
        )

    sorted_hotspots = sorted(
        [(name, cnt) for name, cnt in errors.items() if cnt > 0],
        key=lambda kv: (-kv[1], kv[0]),
    )[:top_tools_limit]
    error_hotspots: list[dict[str, Any]] = []
    for name, err_count in sorted_hotspots:
        error_hotspots.append(
            {
                "tool": _sanitize_single_line(name, 100),
                "errors": err_count,
                "recent_hint": _sanitize_single_line(
                    latest_hint_by_tool.get(name, ""), MAX_ERROR_HINT_LEN
                ),
            }
        )

    clean_goal = _sanitize_single_line(goal, MAX_GOAL_LEN)
    clean_items = [
        cleaned
        for item in (open_items or [])
        if isinstance(item, str)
        for cleaned in (_sanitize_single_line(item, MAX_OPEN_ITEM_LEN),)
        if cleaned
    ][:MAX_OPEN_ITEMS]

    checklist: list[str] = []
    if clean_goal:
        goal_preview = clean_goal if len(clean_goal) <= 240 else clean_goal[:237].rstrip() + "..."
        checklist.append(f"Re-anchor on objective: {goal_preview}")
    if error_hotspots:
        hotspot_names = ", ".join(h["tool"] for h in error_hotspots[:3])
        checklist.append(f"Inspect and resolve error hotspots first: {hotspot_names}")
    if status_info["compactions"]["count"] > 0:
        checklist.append(
            "Re-verify key files/tests directly rather than relying on compacted history."
        )
    if status_info["axes"]["tool_churn"] >= 0.60:
        checklist.append("Break repeated tool loops by switching strategy or narrowing inputs.")
    for item in clean_items:
        checklist.append(f"Complete open item: {item}")
    if not checklist:
        checklist.append(
            "Start with a minimal read-only verification pass before modifying workspace state."
        )

    checklist = [_redact_text(step) for step in checklist]

    summary = {
        "session_id": _redact_text(row["session_id"]),
        "state": status_info["state"],
        "composite_score": status_info["composite_score"],
        "axes": status_info["axes"],
        "token_pressure_pct": status_info["tokens"]["utilization_pct"],
        "approx_input_tokens": status_info["tokens"]["approx_input_tokens"],
        "context_window_tokens": status_info["tokens"]["context_window_tokens"],
        "compaction_count": status_info["compactions"]["count"],
        "consecutive_errors": status_info["tools"]["consecutive_errors"],
        "goal": clean_goal,
        "top_tools": top_tools,
        "error_hotspots": error_hotspots,
        "open_items": clean_items,
        "next_session_checklist": checklist,
        "guidance": status_info["guidance"],
        "redacted": True,
        "generated_at": _now_iso(),
    }

    if output_format == "json":
        return {
            "session_id": summary["session_id"],
            "state": summary["state"],
            "format": "json",
            "redacted": True,
            "summary": summary,
        }

    lines = [
        f"# AutoBot Governor Handoff Brief — `{summary['session_id']}`",
        "",
        f"- **State**: `{summary['state']}` (composite `{summary['composite_score']:.4f}`)",
        (
            f"- **Token Pressure**: `{summary['token_pressure_pct']}%` "
            f"({summary['approx_input_tokens']:,} / {summary['context_window_tokens']:,} tokens, "
            f"compactions: `{summary['compaction_count']}`)"
        ),
        (
            f"- **5-Axis Vector**: ctx=`{summary['axes']['context_pressure']}`, "
            f"entropy=`{summary['axes']['focus_entropy']}`, "
            f"churn=`{summary['axes']['tool_churn']}`, "
            f"err_streak=`{summary['axes']['error_streak_score']}`, "
            f"compaction=`{summary['axes']['compaction_burn']}`"
        ),
    ]
    if clean_goal:
        lines.append(f"- **Active Goal**: {clean_goal}")
    lines.append(f"- **Guidance**: {summary['guidance']}")
    lines.append("")
    lines.append("## Top Tools Used")
    if top_tools:
        for entry in top_tools:
            lines.append(
                f"- `{entry['tool']}`: {entry['calls']} call(s), {entry['errors']} error(s)"
            )
    else:
        lines.append("- None recorded yet.")

    lines.append("")
    lines.append("## Error Hotspots")
    if error_hotspots:
        for spot in error_hotspots:
            hint_suffix = f" — `{spot['recent_hint']}`" if spot["recent_hint"] else ""
            lines.append(f"- `{spot['tool']}`: {spot['errors']} error(s){hint_suffix}")
    else:
        lines.append("- No tool error hotspots recorded.")

    lines.append("")
    lines.append("## Next-Session Starting Checklist")
    for idx, step in enumerate(checklist, start=1):
        lines.append(f"{idx}. {step}")

    markdown = _redact_text("\n".join(lines))
    truncated = False
    if len(markdown) > MAX_HANDOFF_MARKDOWN_CHARS:
        suffix = "\n...[truncated]"
        markdown = markdown[: MAX_HANDOFF_MARKDOWN_CHARS - len(suffix)].rstrip() + suffix
        truncated = True

    if output_format == "markdown":
        return {
            "session_id": summary["session_id"],
            "state": summary["state"],
            "format": "markdown",
            "redacted": True,
            "truncated": truncated,
            "markdown": markdown,
        }

    return {
        "session_id": summary["session_id"],
        "state": summary["state"],
        "format": "both",
        "redacted": True,
        "truncated": truncated,
        "summary": summary,
        "markdown": markdown,
    }


# ── Registered Tools (always return JSON string, never raise) ──────────────


def governor_status(args: dict[str, Any] | None = None, **kwargs: Any) -> str:
    """Return live 5-axis scores, Schmitt-trigger state, token stats, and guidance."""
    del kwargs
    try:
        if args is None:
            args = {}
        if not isinstance(args, Mapping):
            return _err("bad_argument", "args must be a JSON object")

        raw_sid = args.get("session_id")
        target_sid: str | None = None
        if raw_sid is not None and raw_sid != "":
            target_sid = _validate_session_id(raw_sid)
            if target_sid is None:
                return _err(
                    "bad_argument",
                    "session_id must be a non-empty string (1-128 chars, no control characters)",
                )

        include_trajectory = args.get("include_trajectory", False)
        if not isinstance(include_trajectory, bool):
            return _err("bad_argument", "include_trajectory must be a boolean")

        cfg, has_explicit_window = _load_config_with_explicit()
        trajectory: dict[str, Any] | None = None
        eff_cfg = cfg
        axes: GovernorAxes | None = None
        with _DB_LOCK:
            with closing(_open_db()) as conn:
                row = _fetch_target_session(conn, target_sid)
                if row is not None:
                    eff_cfg = _effective_config_for_row(cfg, has_explicit_window, row)
                    axes = _evaluate_row_axes(row, eff_cfg)
                    if include_trajectory:
                        trajectory = _build_trajectory_payload(conn, row["session_id"], axes)

        if row is None:
            if target_sid is not None:
                return _err("session_not_found", f"no tracked session found for '{target_sid}'")
            return _ok(_build_idle_status_payload(cfg, include_trajectory=include_trajectory))

        payload = _build_status_payload(row, eff_cfg, axes=axes)
        if include_trajectory and trajectory is not None:
            payload["trajectory"] = trajectory
        return _ok(payload)
    except PermissionError as exc:
        return _err("storage_refused", str(exc))
    except Exception as exc:
        return _err("internal", f"governor_status failed: {type(exc).__name__}")


def handoff_brief(args: dict[str, Any] | None = None, **kwargs: Any) -> str:
    """Generate a structured, secret-redacted Markdown + JSON session handoff brief."""
    del kwargs
    try:
        if args is None:
            args = {}
        if not isinstance(args, Mapping):
            return _err("bad_argument", "args must be a JSON object")

        raw_sid = args.get("session_id")
        target_sid: str | None = None
        if raw_sid is not None and raw_sid != "":
            target_sid = _validate_session_id(raw_sid)
            if target_sid is None:
                return _err(
                    "bad_argument",
                    "session_id must be a non-empty string (1-128 chars, no control characters)",
                )

        raw_goal = args.get("goal", "")
        if raw_goal is None:
            raw_goal = ""
        if not isinstance(raw_goal, str):
            return _err("bad_argument", "goal must be a string")
        if "\x00" in raw_goal or len(raw_goal) > MAX_RAW_GOAL_LEN:
            return _err(
                "bad_argument",
                f"goal must contain no NUL bytes and be at most {MAX_RAW_GOAL_LEN} characters",
            )

        raw_open = args.get("open_items", [])
        if raw_open is None:
            raw_open = []
        if not isinstance(raw_open, list) or not all(isinstance(x, str) for x in raw_open):
            return _err("bad_argument", "open_items must be an array of strings")
        if len(raw_open) > MAX_RAW_OPEN_ITEMS:
            return _err(
                "bad_argument",
                f"open_items accepts at most {MAX_RAW_OPEN_ITEMS} entries",
            )
        for item in raw_open:
            if "\x00" in item or len(item) > MAX_RAW_OPEN_ITEM_LEN:
                return _err(
                    "bad_argument",
                    f"each open_items entry must contain no NUL bytes and be at most {MAX_RAW_OPEN_ITEM_LEN} characters",
                )

        raw_limit = args.get("top_tools_limit", 8)
        if isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or not (1 <= raw_limit <= 20):
            return _err("bad_argument", "top_tools_limit must be an integer between 1 and 20")

        raw_format = args.get("format", "both")
        if raw_format is None or raw_format == "":
            output_format = "both"
        elif isinstance(raw_format, str) and raw_format.strip().lower() in {
            "markdown",
            "json",
            "both",
        }:
            output_format = raw_format.strip().lower()
        else:
            return _err("bad_argument", "format must be one of 'markdown', 'json', or 'both'")

        cfg, has_explicit_window = _load_config_with_explicit()
        with _DB_LOCK:
            with closing(_open_db()) as conn:
                row = _fetch_target_session(conn, target_sid)

        if row is None:
            if target_sid is not None:
                return _err("session_not_found", f"no tracked session found for '{target_sid}'")
            return _err("no_active_session", "no tracked session available to build a handoff brief")

        eff_cfg = _effective_config_for_row(cfg, has_explicit_window, row)
        payload = _build_handoff_data(
            row,
            eff_cfg,
            goal=raw_goal,
            open_items=raw_open,
            top_tools_limit=raw_limit,
            output_format=output_format,
        )
        return _ok(payload)
    except PermissionError as exc:
        return _err("storage_refused", str(exc))
    except Exception as exc:
        return _err("internal", f"handoff_brief failed: {type(exc).__name__}")


def focus_history(args: dict[str, Any] | None = None, **kwargs: Any) -> str:
    """Query recent tracked sessions and state transitions from SQLite WAL."""
    del kwargs
    try:
        if args is None:
            args = {}
        if not isinstance(args, Mapping):
            return _err("bad_argument", "args must be a JSON object")

        raw_limit = args.get("limit", 10)
        if isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or not (1 <= raw_limit <= 50):
            return _err("bad_argument", "limit must be an integer between 1 and 50")

        raw_sid = args.get("session_id")
        filter_sid: str | None = None
        if raw_sid is not None and raw_sid != "":
            filter_sid = _validate_session_id(raw_sid)
            if filter_sid is None:
                return _err(
                    "bad_argument",
                    "session_id must be a non-empty string (1-128 chars, no control characters)",
                )

        include_transitions = args.get("include_transitions", True)
        if not isinstance(include_transitions, bool):
            return _err("bad_argument", "include_transitions must be a boolean")

        with _DB_LOCK:
            with closing(_open_db()) as conn:
                if filter_sid is not None:
                    s_rows = conn.execute(
                        "SELECT * FROM sessions WHERE session_id = ? ORDER BY updated_at DESC LIMIT ?",
                        (filter_sid, raw_limit),
                    ).fetchall()
                else:
                    s_rows = conn.execute(
                        "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?",
                        (raw_limit,),
                    ).fetchall()

                t_rows = []
                if include_transitions:
                    if filter_sid is not None:
                        t_rows = conn.execute(
                            "SELECT * FROM transitions WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                            (filter_sid, raw_limit),
                        ).fetchall()
                    else:
                        t_rows = conn.execute(
                            "SELECT * FROM transitions ORDER BY id DESC LIMIT ?",
                            (raw_limit,),
                        ).fetchall()

        sessions = [
            {
                "session_id": _redact_text(r["session_id"]),
                "status": r["status"],
                "state": r["state"],
                "composite_score": r["composite_score"],
                "context_pressure": r["context_pressure"],
                "focus_entropy": r["focus_entropy"],
                "tool_churn": r["tool_churn"],
                "error_streak_score": r["error_streak_score"],
                "compaction_burn": r["compaction_burn"],
                "approx_input_tokens": r["approx_input_tokens"],
                "tool_call_count": r["tool_call_count"],
                "tool_error_count": r["tool_error_count"],
                "compaction_count": r["compaction_count"],
                "started_at": r["started_at"],
                "updated_at": r["updated_at"],
                "ended_at": r["ended_at"],
            }
            for r in s_rows
        ]
        transitions = [
            {
                "id": r["id"],
                "session_id": _redact_text(r["session_id"]),
                "from_state": r["from_state"],
                "to_state": r["to_state"],
                "composite_score": r["composite_score"],
                "context_pressure": r["context_pressure"],
                "focus_entropy": r["focus_entropy"],
                "tool_churn": r["tool_churn"],
                "error_streak_score": r["error_streak_score"],
                "compaction_burn": r["compaction_burn"],
                "trigger_hook": r["trigger_hook"],
                "created_at": r["created_at"],
            }
            for r in t_rows
        ]
        return _ok(
            {
                "limit": raw_limit,
                "session_count": len(sessions),
                "sessions": sessions,
                "transition_count": len(transitions),
                "transitions": transitions,
            }
        )
    except PermissionError as exc:
        return _err("storage_refused", str(exc))
    except Exception as exc:
        return _err("internal", f"focus_history failed: {type(exc).__name__}")


def governor_reset(args: dict[str, Any] | None = None, **kwargs: Any) -> str:
    """Reset state and counters for one session_id, or 'all' when confirm=true."""
    del kwargs
    try:
        if args is None or not isinstance(args, Mapping):
            return _err("bad_argument", "args must be a JSON object with session_id")

        session_id = _validate_session_id(args.get("session_id"))
        if session_id is None:
            return _err(
                "bad_argument",
                "session_id is required (1-128 chars, no control characters, or 'all')",
            )

        confirm = args.get("confirm", False)
        if not isinstance(confirm, bool):
            return _err("bad_argument", "confirm must be a boolean")

        if session_id.lower() == "all":
            if not confirm:
                return _err(
                    "confirmation_required",
                    "Pass confirm=true to reset all tracked sessions and transitions.",
                )
            with _DB_LOCK:
                with closing(_open_db()) as conn:
                    cur_s = conn.execute("DELETE FROM sessions")
                    cur_t = conn.execute("DELETE FROM transitions")
                    conn.commit()
                    return _ok(
                        {
                            "scope": "all",
                            "sessions_cleared": cur_s.rowcount,
                            "transitions_cleared": cur_t.rowcount,
                        }
                    )

        with _DB_LOCK:
            with closing(_open_db()) as conn:
                cur_s = conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
                cur_t = conn.execute("DELETE FROM transitions WHERE session_id = ?", (session_id,))
                conn.commit()
                return _ok(
                    {
                        "scope": "session",
                        "session_id": _redact_text(session_id),
                        "existed": cur_s.rowcount > 0,
                        "sessions_cleared": cur_s.rowcount,
                        "transitions_cleared": cur_t.rowcount,
                    }
                )
    except PermissionError as exc:
        return _err("storage_refused", str(exc))
    except Exception as exc:
        return _err("internal", f"governor_reset failed: {type(exc).__name__}")


# ── Slash Command (/autobot) ───────────────────────────────────────────────


def _slash_help() -> str:
    return (
        "AutoBot Governor commands:\n"
        "  /autobot status [session_id]      — Show 5-axis scores, state, and token pressure\n"
        "  /autobot brief [session_id]       — Generate secret-redacted Markdown handoff brief\n"
        "  /autobot history [limit]          — List recent sessions and state transitions (1-50)\n"
        "  /autobot config                   — Show active thresholds, window, and mode (read-only)\n"
        "  /autobot export [session_id]      — Output compact JSON state/trajectory snapshot (read-only)\n"
        "  /autobot reset <session_id>       — Reset counters for one session\n"
        "  /autobot reset all --confirm      — Clear all tracked sessions and transitions\n"
        "  /autobot help                     — Show this command reference"
    )


def _format_slash_config() -> str:
    """Format active governor configuration without touching the filesystem."""
    cfg, has_explicit_window = _load_config_with_explicit()
    mode = "auto_nudge (advisory)" if cfg.auto_nudge else "observe_only"
    window_src = "explicit" if has_explicit_window else "default (auto-adopts model context_length)"
    return (
        f"AutoBot Governor Config (v{PLUGIN_VERSION}):\n"
        f"  Mode: {mode} (auto_nudge={'true' if cfg.auto_nudge else 'false'})\n"
        f"  Context window: {cfg.context_window_tokens:,} tokens ({window_src})\n"
        f"  Thresholds: drift={cfg.drift_threshold:.2f}, handoff={cfg.handoff_threshold:.2f}, "
        f"hysteresis_margin={cfg.hysteresis_margin:.2f}"
    )


def _export_readonly_snapshot(
    target_sid: str | None,
    *,
    explicit_sid: bool = False,
) -> str:
    """Build a compact JSON snapshot without mutating state or creating dirs on fresh HERMES_HOME."""
    cfg, has_explicit_window = _load_config_with_explicit()
    try:
        with _DB_LOCK:
            db_path = _existing_db_path()
            if db_path is None:
                if target_sid is not None and explicit_sid:
                    return json.dumps(
                        {
                            "ok": False,
                            "error": {
                                "code": "session_not_found",
                                "message": _redact_text(
                                    f"no tracked session found for '{target_sid}'"
                                ),
                            },
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                idle = _build_idle_status_payload(cfg, include_trajectory=True)
                snapshot: dict[str, Any] = {
                    "ok": True,
                    "plugin": PLUGIN_NAME,
                    "version": PLUGIN_VERSION,
                    "exported_at": _now_iso(),
                    "config": {
                        **cfg.to_dict(),
                        "mode": "auto_nudge" if cfg.auto_nudge else "observe_only",
                        "context_window_source": "explicit" if has_explicit_window else "default",
                    },
                    **idle,
                }
                return json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))

            with closing(_open_db_readonly(db_path)) as conn:
                has_sessions = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sessions'"
                ).fetchone()
                row = _fetch_target_session(conn, target_sid) if has_sessions is not None else None
                if row is None:
                    if target_sid is not None:
                        return json.dumps(
                            {
                                "ok": False,
                                "error": {
                                    "code": "session_not_found",
                                    "message": _redact_text(
                                        f"no tracked session found for '{target_sid}'"
                                    ),
                                },
                            },
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                    idle = _build_idle_status_payload(cfg, include_trajectory=True)
                    snapshot = {
                        "ok": True,
                        "plugin": PLUGIN_NAME,
                        "version": PLUGIN_VERSION,
                        "exported_at": _now_iso(),
                        "config": {
                            **cfg.to_dict(),
                            "mode": "auto_nudge" if cfg.auto_nudge else "observe_only",
                            "context_window_source": (
                                "explicit" if has_explicit_window else "default"
                            ),
                        },
                        **idle,
                    }
                    return json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))

                eff_cfg = _effective_config_for_row(cfg, has_explicit_window, row)
                axes = _evaluate_row_axes(row, eff_cfg)
                status_payload = _build_status_payload(row, eff_cfg, axes=axes)
                trajectory = _build_trajectory_payload(conn, row["session_id"], axes)
                window_source = (
                    "explicit"
                    if has_explicit_window
                    else (
                        "model_context_length"
                        if eff_cfg.context_window_tokens != cfg.context_window_tokens
                        else "default"
                    )
                )
                snapshot = {
                    "ok": True,
                    "plugin": PLUGIN_NAME,
                    "version": PLUGIN_VERSION,
                    "exported_at": _now_iso(),
                    "config": {
                        **eff_cfg.to_dict(),
                        "mode": "auto_nudge" if eff_cfg.auto_nudge else "observe_only",
                        "context_window_source": window_source,
                    },
                    **status_payload,
                    "trajectory": trajectory,
                }
                return json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
    except PermissionError as exc:
        return json.dumps(
            {"ok": False, "error": {"code": "storage_refused", "message": _redact_text(str(exc))}},
            ensure_ascii=False,
            separators=(",", ":"),
        )
    except Exception as exc:
        return json.dumps(
            {
                "ok": False,
                "error": {
                    "code": "internal",
                    "message": _redact_text(f"export failed: {type(exc).__name__}"),
                },
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )


def slash_command(raw_args: str = "", session_id: str | None = None, **kwargs: Any) -> str:
    """In-session /autobot slash command handler."""
    try:
        effective_sid = _validate_session_id(session_id) or _validate_session_id(
            kwargs.get("session_key")
        )
        text = str(raw_args or "").strip()
        if len(text) > MAX_SLASH_ARGS_LEN:
            return f"AutoBot Governor: command arguments exceed {MAX_SLASH_ARGS_LEN} characters."
        try:
            tokens = shlex.split(text) if text else []
        except ValueError:
            tokens = text.split()

        sub = tokens[0].lower() if tokens else "status"
        rest = tokens[1:]

        if sub in {"help", "-h", "--help"}:
            return _slash_help()

        if sub == "config":
            return _format_slash_config()

        if sub == "export":
            explicit_sid = bool(rest)
            raw_arg_sid = rest[0] if explicit_sid else effective_sid
            target_sid: str | None = None
            if raw_arg_sid is not None and raw_arg_sid != "":
                target_sid = _validate_session_id(raw_arg_sid)
                if target_sid is None:
                    return json.dumps(
                        {
                            "ok": False,
                            "error": {
                                "code": "bad_argument",
                                "message": "session_id must be a non-empty string (1-128 chars, no control characters)",
                            },
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
            return _export_readonly_snapshot(target_sid, explicit_sid=explicit_sid)

        if sub == "status":
            arg_sid = rest[0] if rest else effective_sid
            payload = json.loads(governor_status({"session_id": arg_sid} if arg_sid else {}))
            if not payload.get("ok"):
                return f"AutoBot Governor: {payload['error']['message']}"
            if not payload.get("has_session"):
                return f"AutoBot Governor [{payload['state']}]: {payload['guidance']}"
            axes = payload["axes"]
            tok = payload["tokens"]
            comp = payload["compactions"]
            return (
                f"AutoBot Governor — {payload['session_id']} [{payload['state']}] "
                f"(score={payload['composite_score']:.4f})\n"
                f"  Tokens: {tok['approx_input_tokens']:,}/{tok['context_window_tokens']:,} "
                f"({tok['utilization_pct']}%) | burn={tok['token_burn_velocity']} tok/call | "
                f"compactions={comp['count']}\n"
                f"  Axes: ctx={axes['context_pressure']} entropy={axes['focus_entropy']} "
                f"churn={axes['tool_churn']} err_streak={axes['error_streak_score']} "
                f"compaction={axes['compaction_burn']}\n"
                f"  Guidance: {payload['guidance']}"
            )

        if sub == "brief":
            arg_sid = rest[0] if rest else effective_sid
            payload = json.loads(handoff_brief({"session_id": arg_sid} if arg_sid else {}))
            if not payload.get("ok"):
                return f"AutoBot Governor: {payload['error']['message']}"
            return str(payload["markdown"])

        if sub == "history":
            limit = 10
            if rest:
                try:
                    limit = int(rest[0])
                except ValueError:
                    return "Usage: /autobot history [limit 1-50]"
            payload = json.loads(focus_history({"limit": limit}))
            if not payload.get("ok"):
                return f"AutoBot Governor: {payload['error']['message']}"
            lines = [
                f"AutoBot Governor History (sessions={payload['session_count']}, "
                f"transitions={payload['transition_count']}):"
            ]
            for s in payload["sessions"]:
                lines.append(
                    f"  - {s['session_id']} [{s['state']}/{s['status']}] "
                    f"score={s['composite_score']:.2f} ctx={int(round(s['context_pressure'] * 100))}% "
                    f"tools={s['tool_call_count']} err={s['tool_error_count']}"
                )
            if payload["transitions"]:
                lines.append("Recent Transitions:")
                for tr in payload["transitions"][:10]:
                    lines.append(
                        f"  - {tr['session_id']}: {tr['from_state']} -> {tr['to_state']} "
                        f"(score={tr['composite_score']:.2f}, hook={tr['trigger_hook']})"
                    )
            return "\n".join(lines)

        if sub == "reset":
            if not rest:
                return "Usage: /autobot reset <session_id> | /autobot reset all --confirm"
            target = rest[0]
            confirm = "--confirm" in rest[1:] or "confirm" in [r.lower() for r in rest[1:]]
            payload = json.loads(governor_reset({"session_id": target, "confirm": confirm}))
            if not payload.get("ok"):
                return f"AutoBot Governor: {payload['error']['message']}"
            return (
                f"AutoBot Governor reset ({payload['scope']}): "
                f"sessions_cleared={payload['sessions_cleared']}, "
                f"transitions_cleared={payload['transitions_cleared']}"
            )

        safe_sub = _sanitize_single_line(sub, 40) or "<empty>"
        return f"Unknown subcommand '{safe_sub}'.\n{_slash_help()}"
    except Exception as exc:
        return f"AutoBot Governor error: {type(exc).__name__}"
