---
name: autobot-governor
description: Monitor 5-axis session context pressure, Shannon focus entropy, tool churn, error streaks, and Schmitt-trigger hysteresis states, and generate secret-redacted handoff briefs before session rollover.
---

# Hermes AutoBot Governor

Use the AutoBot Governor tools to keep long autonomous sessions focused and prevent late-context thrashing.

## Core Workflow

1. Call `autobot_governor_status` (optionally with `session_id` and `include_trajectory=true`) to inspect the current Schmitt-trigger state (`CALM`, `FOCUSED`, `DRIFTING`, or `HANDOFF_READY`), composite score, 5-axis vector (`context_pressure`, `focus_entropy`, `tool_churn`, `error_streak_score`, `compaction_burn`), token utilization, recent regime transitions with per-axis deltas, and concrete guidance.
2. When state reaches `DRIFTING`, check which axis is elevated:
   - High `error_streak_score`: stop retrying the failing tool blindly and verify the root cause.
   - High `tool_churn`: break the repeated tool loop and narrow inputs or switch approach.
   - High `context_pressure` or `compaction_burn`: prepare for rollover before critical context details are lost.
3. When state reaches `HANDOFF_READY` (or before delegating to a fresh session / subagent), call `autobot_handoff_brief` with a concise `goal`, any `open_items`, and optional `format` (`"both"` default, `"markdown"`, or `"json"`). The output is secret- and home-path-redacted and bounded (`<= 8,192` chars Markdown).
4. Call `autobot_focus_history` (`limit` 1..50, optional `session_id`) to audit recent sessions and state transitions across runs.
5. Call `autobot_governor_reset` with a specific `session_id` to clear stale session telemetry, or `session_id="all"` with `confirm=true` when the user explicitly requests wiping all tracked history.

## Slash Command

Users can also inspect or export governor state directly in chat with:

- `/autobot status [session_id]`
- `/autobot brief [session_id]`
- `/autobot history [limit]`
- `/autobot config`
- `/autobot export [session_id]`
- `/autobot reset <session_id>` (or `/autobot reset all --confirm`)
- `/autobot help`

## Guardrails

- Never invent telemetry numbers; report the exact metrics returned by `autobot_governor_status` or `autobot_focus_history`.
- Never pass `confirm=true` on `autobot_governor_reset` with `session_id="all"` unless the user explicitly asked to wipe all stored sessions.
- The `pre_llm_call` nudge is opt-in (`auto_nudge: false` by default) and strictly advisory; it never blocks turns or bypasses approval prompts.
