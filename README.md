# hermes-autobot-governor `v1.1.0`

![AutoBot Governor Hermes Plugin Banner](docs/banner.png)

**Context-window-aware Autonomous Bot Governor plugin (`autobot-governor`) for [Hermes Agent](https://github.com/NousResearch/hermes-agent).**

Tracks live 5-axis session telemetry in a local SQLite WAL store, applies a 4-state Schmitt-trigger hysteresis controller (`CALM` → `FOCUSED` → `DRIFTING` → `HANDOFF_READY`) to prevent threshold oscillation, and generates secret-redacted Markdown + JSON handoff briefs for clean session rollover or subagent delegation.

> Independent community plugin by 1nc0gn30 (Zoth Studio). Not affiliated with or endorsed by Nous Research.

## Install

From the Hermes Plugin Catalog:

```bash
hermes plugins install autobot-governor
hermes plugins enable autobot-governor
hermes plugins list | grep autobot-governor
```

Or directly from GitHub:

```bash
hermes plugins install https://github.com/1nc0gn30/hermes-autobot-governor
hermes plugins enable autobot-governor
```

Requirements:
- Hermes Agent `>=0.21.5` (Manifest v2 with `config_schema`, host-isolation ready)
- Python 3.10+ standard library only (zero third-party runtime dependencies, zero API keys, zero network calls)

## 5-Axis Model & Schmitt-Trigger Hysteresis

Each session is continuously scored across 5 normalized axes in `[0.0, 1.0]`:

| Axis | Weight | Formula |
| --- | --- | --- |
| `context_pressure` | `0.35` | `clamp01(approx_input_tokens / context_window_tokens)` |
| `focus_entropy` | `0.15` | Normalized Shannon entropy `H / log2(k)` across the last 20 tool calls (`0.0` if `k <= 1`) |
| `tool_churn` | `0.15` | Repetition ratio `(n - unique) / (n - 1)` across the last 10 tool calls |
| `error_streak_score` | `0.20` | `clamp01(consecutive_errors / 5.0)` |
| `compaction_burn` | `0.15` | `clamp01(0.30 * compaction_count + 0.15 * clamp01(tokens_dropped / context_window_tokens))` |

Composite score: `clamp01(max(weighted_sum, context_pressure))`, ensuring direct context-window saturation escalates promptly even when error counts are zero.

**Schmitt-trigger hysteresis**:
- Upward escalation fires immediately when the composite score crosses `drift_threshold` (`0.62`) or `handoff_threshold` (`0.80`).
- Downward release requires the score to drop below `threshold - hysteresis_margin` (`0.06` dead-band), eliminating state chatter around boundary oscillations.

## Lifecycle Hooks

| Hook | Behavior |
| --- | --- |
| `on_session_start` | Initializes or resets the session row in `<HERMES_HOME>/plugin-data/autobot-governor/governor.db` and enforces the session retention cap (`1,000` sessions). |
| `post_tool_call` | Records sanitized tool name, outcome (`status`, error fields, and bounded JSON/text fallback when `status` is unset), duration, rolling histogram (capped at 256 distinct tools per session), and consecutive error streak. |
| `post_api_request` | Updates prompt-cache-aware token totals (`max(prompt_tokens, input_tokens + cache_read_tokens + cache_write_tokens)`), adopts reported model `context_length` when `context_window_tokens` is not explicitly configured, and tracks API call count plus rolling token-burn velocity (tokens/call). |
| `post_compaction` | Increments compaction count, carries forward cumulative compaction pressure across rotating compactions (`old_session_id` → `session_id`), records `before_tokens` → `after_tokens` drop, and updates live token pressure. |
| `pre_llm_call` | Reactivates multi-turn session status, recomputes 5-axis telemetry and Schmitt-trigger state. Returns `None` by default; when opt-in `auto_nudge: true` AND state is `DRIFTING` or `HANDOFF_READY`, injects a compact (`<= 400` chars) `<autobot_governor>` hint. Never blocks turns. |
| `on_session_end` | Records final turn/session state, status (`ended`), end reason (`reason` / `turn_exit_reason` / `failed` / `interrupted`), and UTC timestamp. |

## Tools, Slash Command & Skill

Toolset: `autobot_governor`

| Tool | Purpose |
| --- | --- |
| `autobot_governor_status` | Live 5-axis scores, Schmitt-trigger state, token utilization, burn velocity, compaction metrics, and actionable guidance. Pass optional `include_trajectory: true` (default `false`) to include recent regime transitions and per-axis 5-axis deltas. |
| `autobot_handoff_brief` | Secret-redacted handoff brief with top tools used, error hotspots, token pressure, and next-session checklist. Pass optional `format` (`"both"` default, `"markdown"`, or `"json"`) to select output shape. |
| `autobot_focus_history` | Recent tracked sessions and Schmitt-trigger state transitions from SQLite WAL (`limit` 1..50). |
| `autobot_governor_reset` | Reset stored state for one `session_id`, or `session_id: "all"` with `confirm: true`. |

Slash command: `/autobot [status | brief | history | config | export | reset | help]`

- `/autobot config` — Read-only display of active thresholds, context window source, and operating mode (`observe_only` or `auto_nudge`); does not touch the filesystem.
- `/autobot export [session_id]` — Read-only compact JSON snapshot of the current governor state, config, and trajectory; never mutates state and never creates directories or database files on a fresh `HERMES_HOME`.

Bundled skill: `skills/autobot-governor/SKILL.md`

## Configuration

Configure via `hermes plugins config autobot-governor` or Hermes Desktop plugin settings:

| Setting | Type | Default | Range / Notes |
| --- | --- | --- | --- |
| `context_window_tokens` | `int` | `200000` | `1024`–`4000000`; nominal token budget for `context_pressure`. |
| `drift_threshold` | `float` | `0.62` | `0.20`–`0.90`; composite score to enter `DRIFTING`. |
| `handoff_threshold` | `float` | `0.80` | `0.35`–`0.98`; composite score to enter `HANDOFF_READY` (kept `>= drift_threshold + 0.05`). |
| `hysteresis_margin` | `float` | `0.06` | `0.01`–`0.25`; Schmitt-trigger release dead-band width. |
| `auto_nudge` | `bool` | `false` | Opt-in compact context hint on `pre_llm_call` during `DRIFTING` / `HANDOFF_READY`. |

## Examples

Check live telemetry (with optional `include_trajectory: true`):

```json
// Tool call: autobot_governor_status {"session_id": "sess-42", "include_trajectory": true}
{
  "ok": true,
  "has_session": true,
  "session_id": "sess-42",
  "status": "active",
  "state": "DRIFTING",
  "composite_score": 0.65,
  "axes": {
    "context_pressure": 0.65,
    "focus_entropy": 0.8113,
    "tool_churn": 0.5556,
    "error_streak_score": 0.4,
    "compaction_burn": 0.3375
  },
  "tokens": {
    "approx_input_tokens": 130000,
    "context_window_tokens": 200000,
    "utilization_pct": 65.0,
    "api_call_count": 12,
    "token_burn_velocity": 10833.3,
    "estimated_calls_remaining": 6
  },
  "trajectory": {
    "transition_count": 2,
    "transitions": [ "...recent regime transitions with per-step deltas..." ],
    "axis_deltas": {
      "context_pressure": 0.4,
      "focus_entropy": 0.8113,
      "tool_churn": 0.5556,
      "error_streak_score": 0.4,
      "compaction_burn": 0.3375,
      "composite_score": 0.4
    },
    "baseline_source": "earliest_recent_transition",
    "baseline_state": "FOCUSED",
    "baseline_at": "2026-12-14T16:40:00Z"
  },
  "guidance": "Session is drifting (high context pressure, consecutive tool failures, compaction burn). Narrow scope, verify root cause before retrying, or call autobot_handoff_brief if context keeps growing."
}
```

Generate a redacted handoff brief (supports `format: "both" | "markdown" | "json"`, defaulting to `"both"`):

```json
// Tool call: autobot_handoff_brief {"session_id": "sess-42", "goal": "Finish API pagination tests", "open_items": ["Add cursor edge test"], "format": "both"}
{
  "ok": true,
  "session_id": "sess-42",
  "state": "DRIFTING",
  "format": "both",
  "redacted": true,
  "truncated": false,
  "summary": { "...": "..." },
  "markdown": "# AutoBot Governor Handoff Brief — `sess-42`\n..."
}
```

### Error Codes

Every tool handler returns JSON and never raises. Failures use `{"ok": false, "error": {"code": "...", "message": "..."}}`:

- `bad_argument` — Invalid parameter type, length, range, or control characters.
- `session_not_found` — Requested `session_id` does not exist in the store.
- `no_active_session` — `autobot_handoff_brief` called before any session was recorded.
- `confirmation_required` — `autobot_governor_reset` with `session_id: "all"` requires `confirm: true`.
- `storage_refused` — Target plugin-data directory or database path is a symlink.
- `internal` — Unexpected storage or runtime error (fail-closed, redacted message).

## Disclosures & Trust Model (NousResearch Rule 13)

- **Network access**: None. This plugin performs zero outbound or loopback network requests.
- **Subprocesses**: None. This plugin spawns zero external commands or background daemons.
- **Filesystem persistence, corrupt-DB recovery & retention bounds**: All durable writes are strictly confined to `<HERMES_HOME>/plugin-data/autobot-governor/governor.db` (SQLite WAL with automatic `DELETE` fallback on non-WAL filesystems, `busy_timeout=5000`, thread-safe locking, and owner-only `0o600` permissions on POSIX). On open, `PRAGMA integrity_check(1)` verifies database integrity; if corruption or a corruption `sqlite3.DatabaseError` is detected (for example after sudden power loss or reboot), the connection is closed, the corrupt `.db` plus any `-wal`/`-shm`/`-journal` sidecars are quarantined to `<name>.corrupt.<utc_timestamp>`, and a fresh schema is re-initialized automatically. Symlinked `plugin-data`, plugin target directory, database file, or SQLite sidecars (`-wal`, `-shm`, `-journal`) are refused, and path containment under `<HERMES_HOME>` is verified. Storage stays bounded over long-term use: at most `1,000` sessions (oldest ended sessions pruned first with orphan transition cleanup), `5,000` state transitions, `50` recent tool samples, `20` token samples, and `256` distinct tool keys per session. Read-only `/autobot config` and `/autobot export` never mutate state and never create directories on a fresh `HERMES_HOME`. Nothing is ever written into the plugin install directory.
- **Credentials & redaction**: Never reads Hermes `.env` files, `auth.json`, credential stores, or global configuration files directly. Every persisted error hint, session metadata field, error response, and rendered handoff brief (`<= 8,192` chars Markdown cap) is scrubbed via `ctx.redact_text(text, force=True)` (when bound in Hermes) plus ReDoS-safe fallback regexes for bearer/basic auth, key-value secrets, API/JWT/cloud/registry tokens, private-key blocks, URL userinfo and secret query parameters, ANSI/control characters, and local home directory paths (Linux, macOS, and Windows).
- **Execution safety & approvals**: All 6 hooks (`on_session_start`, `post_tool_call`, `post_api_request`, `post_compaction`, `pre_llm_call`, `on_session_end`) are fail-open (`try/except Exception`), bounded, and strictly observational unless `auto_nudge` is explicitly enabled (default `false`). Even with `auto_nudge: true`, `pre_llm_call` only returns an advisory `<= 400`-character context hint; it never blocks turns, never auto-approves commands, never bypasses Hermes approval prompts, and never stalls unattended runs.
- **Isolation & updates**: Compatible with Hermes `plugins.isolation: host` (`host_ready: true`). No self-updating code and no external telemetry. See [`SECURITY.md`](SECURITY.md) for the full security policy and responsible disclosure process, and [`CHANGELOG.md`](CHANGELOG.md) for release notes.

## Development

```bash
PYTHONDONTWRITEBYTECODE=1 pytest -v
ruff check .
hermes plugins validate --install-deps --json .
hermes plugins doctor . --ci
```

## License & Attribution

MIT © 2026 Neal Frazier Tech (1nc0gn30)

Engineered by Neal Frazier Tech (@1nc0gn30) • NullAI Platform · [github.com/1nc0gn30/hermes-autobot-governor](https://github.com/1nc0gn30/hermes-autobot-governor) · [nullai.tech](https://nullai.tech)
