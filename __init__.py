"""Hermes AutoBot Governor plugin entry point."""

from __future__ import annotations

from pathlib import Path

from . import schemas, tools

__version__ = tools.PLUGIN_VERSION


def register(ctx) -> None:
    """Register AutoBot Governor hooks, tools, slash command, and bundled skill."""
    tools.bind_context(ctx)
    if hasattr(ctx, "on_unload"):
        ctx.on_unload(tools.shutdown)

    ctx.register_hook("on_session_start", tools.on_session_start)
    ctx.register_hook("post_tool_call", tools.post_tool_call)
    ctx.register_hook("post_api_request", tools.post_api_request)
    ctx.register_hook("post_compaction", tools.post_compaction)
    ctx.register_hook("pre_llm_call", tools.pre_llm_call)
    ctx.register_hook("on_session_end", tools.on_session_end)

    ctx.register_tool(
        name="autobot_governor_status",
        toolset="autobot_governor",
        schema=schemas.GOVERNOR_STATUS,
        handler=tools.governor_status,
    )
    ctx.register_tool(
        name="autobot_handoff_brief",
        toolset="autobot_governor",
        schema=schemas.HANDOFF_BRIEF,
        handler=tools.handoff_brief,
    )
    ctx.register_tool(
        name="autobot_focus_history",
        toolset="autobot_governor",
        schema=schemas.FOCUS_HISTORY,
        handler=tools.focus_history,
    )
    ctx.register_tool(
        name="autobot_governor_reset",
        toolset="autobot_governor",
        schema=schemas.GOVERNOR_RESET,
        handler=tools.governor_reset,
    )

    if hasattr(ctx, "register_command"):
        ctx.register_command(
            name="autobot",
            handler=tools.slash_command,
            description="Inspect AutoBot Governor telemetry, config, trajectory exports, handoff briefs, or focus history",
            args_hint="[status | brief | history | config | export | reset | help]",
        )

    if hasattr(ctx, "register_skill"):
        skills_dir = Path(__file__).parent / "skills"
        if skills_dir.is_dir():
            for child in sorted(skills_dir.iterdir()):
                skill_md = child / "SKILL.md"
                if skill_md.exists():
                    ctx.register_skill(child.name, skill_md)
