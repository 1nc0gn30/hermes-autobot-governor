# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `1.1.x` | Yes |
| `1.0.x` | Security fixes via upgrade to `1.1.x` |

## Local-Only Trust Model & Architecture

`hermes-autobot-governor` is a Python 3.10+ standard-library-only plugin for Hermes Agent (`manifest_version: 2`, `plugins.isolation: host` / `host_ready: true`).

### Network, Subprocess, and Credential Boundaries (NousResearch Rules 11, 12, 13)

- **Zero network access**: Performs no outbound, inbound, or loopback network calls and uses no external telemetry or update checks.
- **Zero subprocesses**: Spawns no shell commands, external binaries, or background daemons.
- **Zero third-party dependencies**: Runtime uses only Python 3.10+ standard library modules (plus optional guarded `hermes_constants` import with `ImportError` fallback).
- **Zero credential reads**: Never reads `.env`, `auth.json`, OS keychains, SSH keys, cloud credential files, or global Hermes secret files.
- **Strict host-isolation API surface**: Uses only official `PluginContext` methods (`register_tool`, `register_hook`, `register_command`, `register_skill`, `get_config`, `redact_text`, `on_unload`). Never monkeypatches Hermes internals or calls host-unsafe APIs (`register_cli_command`, `post_message`, `fork_session`).

### Filesystem Persistence & Corrupt-DB Recovery

- All persistent writes are confined to `<HERMES_HOME>/plugin-data/autobot-governor/governor.db` (SQLite WAL with automatic `DELETE` fallback, `busy_timeout=5000`, thread lock, and POSIX `0o700` directory / `0o600` file permissions).
- Never writes into the plugin install directory.
- Read-only slash commands (`/autobot config` and `/autobot export`) never mutate state and never create directories or database files on a fresh `HERMES_HOME`.
- Path hardening refuses symlinked `plugin-data`, plugin directory, database file, or SQLite sidecars (`-wal`, `-shm`, `-journal`) and verifies resolved containment inside `HERMES_HOME`.
- **Corrupt-DB auto-quarantine**: On open, `PRAGMA integrity_check(1)` verifies database integrity. If the database fails integrity checking or raises a corruption `sqlite3.DatabaseError` (for example after sudden power loss), the connection is closed, the corrupt `.db` (plus optional `-wal`, `-shm`, and `-journal` sidecars) is renamed to `<name>.corrupt.<utc_timestamp>`, and a clean schema is re-initialized automatically.
- **Retention caps**: Storage is strictly bounded (`1,000` sessions, `5,000` transitions, `50` recent tool samples, `20` token samples, `256` distinct tool keys per session).

### Secret Redaction & Execution Safety

- Every persisted error hint, session metadata field, tool error message, trajectory export, and handoff brief (`<= 8,192` chars Markdown cap) is scrubbed through `ctx.redact_text(text, force=True)` (when bound in Hermes) followed by linear-time, ReDoS-safe fallback regexes covering private key blocks, authorization headers, key-value credentials, bearer/API/JWT/cloud/registry tokens, URL userinfo and sensitive query parameters, ANSI escapes, control characters, and local user home paths.
- All six lifecycle hooks (`on_session_start`, `post_tool_call`, `post_api_request`, `post_compaction`, `pre_llm_call`, `on_session_end`) are fail-open (`try/except Exception`) and never block turns, auto-approve actions, or bypass Hermes approval gates. The optional `pre_llm_call` hint (`auto_nudge`, default `false`) is capped at `400` characters and is strictly advisory.

## Responsible Disclosure

If you discover a security issue in `hermes-autobot-governor`:

1. **Do not open a public GitHub issue** containing exploit details or sensitive traces.
2. Report privately via GitHub Security Advisories at:
   `https://github.com/1nc0gn30/hermes-autobot-governor/security/advisories/new`
3. Include reproduction steps, affected version, Hermes Agent version, and impact assessment.

Maintainer target response: initial acknowledgement within 72 hours and coordinated fix release upon verification.

---

Engineered by Neal Frazier Tech (@1nc0gn30) • NullAI Platform (MIT © 2026 Neal Frazier Tech (1nc0gn30)).
