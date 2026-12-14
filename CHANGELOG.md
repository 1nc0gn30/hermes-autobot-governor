# Changelog

All notable changes to `hermes-autobot-governor` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-12-14

### Added
- **SQLite corrupt-DB auto-quarantine**: Runs `PRAGMA integrity_check(1)` on database open and catches corruption `sqlite3.DatabaseError` exceptions. On corruption (for example after sudden power loss or reboot), closes the connection, renames `governor.db` and any present `-wal` / `-shm` / `-journal` sidecars to `<name>.corrupt.<utc_timestamp>`, and re-initializes a fresh schema automatically.
- **`autobot_governor_status` trajectory output**: Added optional `include_trajectory: bool` (default `false`) parameter returning recent Schmitt-trigger regime transitions (with per-transition step deltas) and session-level 5-axis deltas.
- **`autobot_handoff_brief` format selector**: Added optional `format` parameter (`"markdown" | "json" | "both"`, default `"both"`) to return Markdown only, structured JSON summary only, or both while keeping full redaction and backwards-compatible defaults.
- **Read-only slash subcommands**: Added `/autobot config` (prints active thresholds, context window, and operating mode without touching disk) and `/autobot export [session_id]` (emits a compact JSON snapshot of state and trajectory using read-only SQLite access without mutating state or creating directories on a fresh `HERMES_HOME`).
- **Repository documentation & banner**: Embedded `docs/banner.png` in `README.md`, added `SECURITY.md` with Rule 11/12/13 disclosures and responsible disclosure instructions, and added `CHANGELOG.md`.
- **Expanded test coverage**: Added tests for corrupt-DB auto-quarantine (including `-wal`/`-shm` sidecars), `include_trajectory=true`, `format` modes on `autobot_handoff_brief`, `/autobot config`, `/autobot export` (including fresh `HERMES_HOME` read-only verification), hot-reload lifecycle (`register` -> `on_unload` -> `register`), multi-profile `HERMES_HOME` switching, and thread concurrency.

### Changed
- Upgraded GitHub Actions workflow `.github/workflows/ci.yml` to `actions/checkout@v7` and `actions/setup-python@v7` with `NousResearch/hermes-agent/.github/actions/plugin-validate@main` (`path: .`).
- Exported `__version__ = "1.1.0"` from package `__init__.py` (`PLUGIN_VERSION` in `tools.py`).

## [1.0.0] - 2026-06-01

### Added
- Initial release of `autobot-governor` (`manifest_version: 2`, `api_version: 1`, `plugins.isolation: host` ready, Python 3.10+ stdlib-only).
- 5-axis telemetry engine (`context_pressure`, `focus_entropy`, `tool_churn`, `error_streak_score`, `compaction_burn`) with 4-state Schmitt-trigger hysteresis (`CALM` -> `FOCUSED` -> `DRIFTING` -> `HANDOFF_READY`).
- Six fail-open lifecycle hooks (`on_session_start`, `post_tool_call`, `post_api_request`, `post_compaction`, `pre_llm_call`, `on_session_end`) with opt-in advisory `auto_nudge` (`<= 400` chars).
- Four registered tools (`autobot_governor_status`, `autobot_handoff_brief`, `autobot_focus_history`, `autobot_governor_reset`), `/autobot` slash command, and bundled `skills/autobot-governor/SKILL.md`.
- Local SQLite WAL persistence under `<HERMES_HOME>/plugin-data/autobot-governor/governor.db` with symlink refusal, path containment verification, retention bounds, and `ctx.redact_text(force=True)` + ReDoS-safe fallback secret/path redaction.
