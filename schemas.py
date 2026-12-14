"""JSON Schemas for Hermes AutoBot Governor tools."""

from __future__ import annotations

GOVERNOR_STATUS = {
    "name": "autobot_governor_status",
    "description": (
        "Inspect live 5-axis AutoBot Governor telemetry (context_pressure, focus_entropy, "
        "tool_churn, error_streak_score, compaction_burn), Schmitt-trigger state "
        "(CALM, FOCUSED, DRIFTING, HANDOFF_READY), token utilization, compaction count, "
        "and actionable guidance for a session."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "session_id": {
                "type": "string",
                "description": (
                    "Optional session identifier to inspect. Omit to inspect the most "
                    "recently updated active session."
                ),
            },
            "include_trajectory": {
                "type": "boolean",
                "default": False,
                "description": (
                    "Optional flag to include recent Schmitt-trigger regime transitions "
                    "and per-axis 5-axis deltas for the session (default false)."
                ),
            },
        },
        "required": [],
    },
}

HANDOFF_BRIEF = {
    "name": "autobot_handoff_brief",
    "description": (
        "Generate a structured, secret-redacted Markdown + JSON handoff brief "
        "summarizing top tools used, error hotspots, token pressure, compactions, "
        "and a next-session starting checklist for clean session rollover or subagent delegation."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "session_id": {
                "type": "string",
                "description": (
                    "Optional session identifier. Omit to target the most recently "
                    "updated active session."
                ),
            },
            "goal": {
                "type": "string",
                "description": (
                    "Optional concise description of the active objective to include "
                    "in the redacted handoff brief (max 1000 chars)."
                ),
            },
            "open_items": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Optional list of remaining tasks or verification items to carry "
                    "forward into the next session (max 20 items)."
                ),
            },
            "top_tools_limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 20,
                "default": 8,
                "description": "Maximum number of top tools to include in the brief (1-20).",
            },
            "format": {
                "type": "string",
                "enum": ["markdown", "json", "both"],
                "default": "both",
                "description": (
                    "Output format: 'both' (default, returns structured JSON summary and Markdown), "
                    "'markdown' (Markdown brief only), or 'json' (structured JSON summary only)."
                ),
            },
        },
        "required": [],
    },
}

FOCUS_HISTORY = {
    "name": "autobot_focus_history",
    "description": (
        "Query recent tracked sessions and Schmitt-trigger state transitions from the "
        "local SQLite WAL governor store."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 50,
                "default": 10,
                "description": "Maximum number of sessions and transitions to return (1-50).",
            },
            "session_id": {
                "type": "string",
                "description": "Optional session_id filter for returned transitions.",
            },
            "include_transitions": {
                "type": "boolean",
                "default": True,
                "description": "Whether to include state transition history rows.",
            },
        },
        "required": [],
    },
}

GOVERNOR_RESET = {
    "name": "autobot_governor_reset",
    "description": (
        "Reset stored AutoBot Governor counters and state for one session_id, or pass "
        "session_id='all' with confirm=true to clear all tracked sessions."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "session_id": {
                "type": "string",
                "description": "Target session_id to reset, or 'all' to clear every session.",
            },
            "confirm": {
                "type": "boolean",
                "default": False,
                "description": "Required to be true when session_id is 'all'.",
            },
        },
        "required": ["session_id"],
    },
}
