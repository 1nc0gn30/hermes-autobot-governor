"""Pure mathematical engine for Hermes AutoBot Governor.

Implements 5-axis session telemetry (context pressure, normalized Shannon focus
entropy, tool churn, error streak score, compaction burn) and a 4-state
Schmitt-trigger hysteresis controller (CALM -> FOCUSED -> DRIFTING -> HANDOFF_READY).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

STATES: tuple[str, ...] = ("CALM", "FOCUSED", "DRIFTING", "HANDOFF_READY")

# Composite axis weights (sum == 1.00)
W_CONTEXT_PRESSURE = 0.35
W_FOCUS_ENTROPY = 0.15
W_TOOL_CHURN = 0.15
W_ERROR_STREAK = 0.20
W_COMPACTION_BURN = 0.15

DEFAULT_CONTEXT_WINDOW_TOKENS = 200_000
DEFAULT_DRIFT_THRESHOLD = 0.62
DEFAULT_HANDOFF_THRESHOLD = 0.80
DEFAULT_HYSTERESIS_MARGIN = 0.06
DEFAULT_AUTO_NUDGE = False

ENTROPY_WINDOW_SIZE = 20
CHURN_WINDOW_SIZE = 10
ERROR_STREAK_SATURATION = 5.0
FOCUSED_ENTER_DEFAULT = 0.15


def clamp01(value: float) -> float:
    """Clamp a finite numeric value into [0.0, 1.0]."""
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        return 0.0
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return float(value)


def _safe_int(raw: Any, default: int, lo: int, hi: int) -> int:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        if isinstance(raw, float) and not math.isfinite(raw):
            return default
        val = int(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(lo, min(hi, val))


def _safe_float(raw: Any, default: float, lo: float, hi: float) -> float:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val):
        return default
    return round(max(lo, min(hi, val)), 4)


def _safe_bool(raw: Any, default: bool) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in {"true", "1", "yes", "on"}:
            return True
        if low in {"false", "0", "no", "off"}:
            return False
    return default


def _normalize_config_values(
    *,
    context_window_tokens: Any,
    drift_threshold: Any,
    handoff_threshold: Any,
    hysteresis_margin: Any,
    auto_nudge: Any,
) -> tuple[int, float, float, float, bool]:
    ctx_tokens = _safe_int(
        context_window_tokens,
        DEFAULT_CONTEXT_WINDOW_TOKENS,
        1024,
        4_000_000,
    )
    drift = _safe_float(drift_threshold, DEFAULT_DRIFT_THRESHOLD, 0.20, 0.90)
    handoff = _safe_float(handoff_threshold, DEFAULT_HANDOFF_THRESHOLD, 0.35, 0.98)
    margin = _safe_float(hysteresis_margin, DEFAULT_HYSTERESIS_MARGIN, 0.01, 0.25)
    nudge = _safe_bool(auto_nudge, DEFAULT_AUTO_NUDGE)

    # Enforce strict ordering: drift + 0.05 <= handoff
    if handoff < round(drift + 0.05, 4):
        handoff = min(0.98, round(drift + 0.05, 4))
        if drift > round(handoff - 0.05, 4):
            drift = max(0.20, round(handoff - 0.05, 4))

    # Keep hysteresis margin strictly smaller than threshold separation where possible
    max_margin = max(0.01, round(min(0.25, drift - 0.08), 4))
    if margin > max_margin:
        margin = max_margin

    return ctx_tokens, drift, handoff, margin, nudge


@dataclass(frozen=True)
class GovernorConfig:
    """Validated, threshold-ordered Governor policy parameters."""

    context_window_tokens: int = DEFAULT_CONTEXT_WINDOW_TOKENS
    drift_threshold: float = DEFAULT_DRIFT_THRESHOLD
    handoff_threshold: float = DEFAULT_HANDOFF_THRESHOLD
    hysteresis_margin: float = DEFAULT_HYSTERESIS_MARGIN
    auto_nudge: bool = DEFAULT_AUTO_NUDGE

    def __post_init__(self) -> None:
        ctx_tokens, drift, handoff, margin, nudge = _normalize_config_values(
            context_window_tokens=self.context_window_tokens,
            drift_threshold=self.drift_threshold,
            handoff_threshold=self.handoff_threshold,
            hysteresis_margin=self.hysteresis_margin,
            auto_nudge=self.auto_nudge,
        )
        object.__setattr__(self, "context_window_tokens", ctx_tokens)
        object.__setattr__(self, "drift_threshold", drift)
        object.__setattr__(self, "handoff_threshold", handoff)
        object.__setattr__(self, "hysteresis_margin", margin)
        object.__setattr__(self, "auto_nudge", nudge)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None = None) -> "GovernorConfig":
        src = raw if isinstance(raw, Mapping) else {}
        return cls(
            context_window_tokens=src.get("context_window_tokens"),
            drift_threshold=src.get("drift_threshold"),
            handoff_threshold=src.get("handoff_threshold"),
            hysteresis_margin=src.get("hysteresis_margin"),
            auto_nudge=src.get("auto_nudge"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_window_tokens": self.context_window_tokens,
            "drift_threshold": self.drift_threshold,
            "handoff_threshold": self.handoff_threshold,
            "hysteresis_margin": self.hysteresis_margin,
            "auto_nudge": self.auto_nudge,
        }


@dataclass(frozen=True)
class GovernorAxes:
    """Normalized 5-axis telemetry vector and composite score."""

    context_pressure: float
    focus_entropy: float
    tool_churn: float
    error_streak_score: float
    compaction_burn: float
    composite_score: float

    def to_dict(self) -> dict[str, float]:
        return {
            "context_pressure": self.context_pressure,
            "focus_entropy": self.focus_entropy,
            "tool_churn": self.tool_churn,
            "error_streak_score": self.error_streak_score,
            "compaction_burn": self.compaction_burn,
        }


def _finite_pos_num(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return 0.0
    return float(value) if value > 0 else 0.0


def compute_context_pressure(approx_input_tokens: int, context_window_tokens: int) -> float:
    """Compute normalized context-window utilization in [0.0, 1.0]."""
    tokens = _finite_pos_num(approx_input_tokens)
    window = _finite_pos_num(context_window_tokens)
    if tokens <= 0.0 or window <= 0.0:
        return 0.0
    return round(clamp01(tokens / window), 4)


def compute_focus_entropy(tool_names: Sequence[str], window: int = ENTROPY_WINDOW_SIZE) -> float:
    """Compute normalized Shannon entropy H / log2(k) over recent tool calls.

    Returns 0.0 when fewer than 2 distinct tools appear in the window, and 1.0
    when calls are uniformly distributed across k >= 2 distinct tools.
    """
    if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
        return 0.0
    if not isinstance(tool_names, Sequence) or isinstance(tool_names, (str, bytes)):
        return 0.0
    recent = [str(t).strip() for t in tool_names[-window:] if isinstance(t, str) and t.strip()]
    total = len(recent)
    if total == 0:
        return 0.0
    counts: dict[str, int] = {}
    for name in recent:
        counts[name] = counts.get(name, 0) + 1
    k = len(counts)
    if k <= 1:
        return 0.0
    entropy = 0.0
    for count in counts.values():
        p = count / total
        if p > 0.0:
            entropy -= p * math.log2(p)
    max_entropy = math.log2(k)
    if max_entropy <= 0.0:
        return 0.0
    return round(clamp01(entropy / max_entropy), 4)


def compute_tool_churn(tool_names: Sequence[str], window: int = CHURN_WINDOW_SIZE) -> float:
    """Compute repetition fraction of identical tool names in the last `window` calls.

    Uses `(n - unique) / (n - 1)` for `n >= 2` so completely distinct calls yield
    0.0 and identical repeated calls yield 1.0.
    """
    if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
        return 0.0
    if not isinstance(tool_names, Sequence) or isinstance(tool_names, (str, bytes)):
        return 0.0
    recent = [str(t).strip() for t in tool_names[-window:] if isinstance(t, str) and t.strip()]
    n = len(recent)
    if n <= 1:
        return 0.0
    unique = len(set(recent))
    return round(clamp01((n - unique) / float(n - 1)), 4)


def compute_error_streak_score(consecutive_errors: int) -> float:
    """Scale consecutive tool failures into [0.0, 1.0] (saturates at 5)."""
    errs = _finite_pos_num(consecutive_errors)
    if errs <= 0.0:
        return 0.0
    return round(clamp01(errs / ERROR_STREAK_SATURATION), 4)


def compute_compaction_burn(
    compaction_count: int,
    tokens_dropped: int,
    context_window_tokens: int,
) -> float:
    """Compute compaction pressure from compaction count and cumulative tokens dropped."""
    count = _finite_pos_num(compaction_count)
    if count <= 0.0:
        return 0.0
    count_component = 0.30 * count
    dropped = _finite_pos_num(tokens_dropped)
    window = _finite_pos_num(context_window_tokens)
    drop_ratio = clamp01(dropped / window) if dropped > 0.0 and window > 0.0 else 0.0
    return round(clamp01(count_component + 0.15 * drop_ratio), 4)


def evaluate_axes(
    *,
    approx_input_tokens: int,
    recent_tool_names: Sequence[str],
    consecutive_errors: int,
    compaction_count: int,
    compaction_tokens_dropped: int,
    config: GovernorConfig,
) -> GovernorAxes:
    """Evaluate all 5 Governor axes and their bounded composite score."""
    ctx_pressure = compute_context_pressure(approx_input_tokens, config.context_window_tokens)
    entropy = compute_focus_entropy(recent_tool_names)
    churn = compute_tool_churn(recent_tool_names)
    err_score = compute_error_streak_score(consecutive_errors)
    comp_burn = compute_compaction_burn(
        compaction_count,
        compaction_tokens_dropped,
        config.context_window_tokens,
    )
    weighted = (
        W_CONTEXT_PRESSURE * ctx_pressure
        + W_FOCUS_ENTROPY * entropy
        + W_TOOL_CHURN * churn
        + W_ERROR_STREAK * err_score
        + W_COMPACTION_BURN * comp_burn
    )
    composite = round(clamp01(max(weighted, ctx_pressure)), 4)
    return GovernorAxes(
        context_pressure=ctx_pressure,
        focus_entropy=entropy,
        tool_churn=churn,
        error_streak_score=err_score,
        compaction_burn=comp_burn,
        composite_score=composite,
    )


def schmitt_next_state(prev_state: str, score: float, config: GovernorConfig) -> str:
    """Apply Schmitt-trigger hysteresis across CALM -> FOCUSED -> DRIFTING -> HANDOFF_READY.

    Upward transitions fire immediately when `score` crosses an upper threshold.
    Downward transitions require `score` to fall below `threshold - hysteresis_margin`,
    eliminating rapid state chatter around threshold boundaries.
    """
    current = prev_state if prev_state in STATES else "CALM"
    s = clamp01(score)

    drift_up = config.drift_threshold
    handoff_up = config.handoff_threshold
    margin = config.hysteresis_margin

    focused_up = round(min(FOCUSED_ENTER_DEFAULT, max(0.05, drift_up - 2.0 * margin)), 4)
    focused_down = round(max(0.02, focused_up - margin), 4)
    drift_down = round(max(focused_up, drift_up - margin), 4)
    handoff_down = round(max(drift_down + 0.01, handoff_up - margin), 4)
    if handoff_down >= handoff_up:
        handoff_down = round(max(0.0, handoff_up - 0.01), 4)

    # Immediate escalation when crossing upper thresholds
    if s >= handoff_up:
        return "HANDOFF_READY"

    if current == "HANDOFF_READY":
        if s >= handoff_down:
            return "HANDOFF_READY"
        if s >= drift_down:
            return "DRIFTING"
        if s >= focused_down:
            return "FOCUSED"
        return "CALM"

    if s >= drift_up:
        return "DRIFTING"

    if current == "DRIFTING":
        if s >= drift_down:
            return "DRIFTING"
        if s >= focused_down:
            return "FOCUSED"
        return "CALM"

    if s >= focused_up:
        return "FOCUSED"

    if current == "FOCUSED":
        if s >= focused_down:
            return "FOCUSED"
        return "CALM"

    return "CALM"


def guidance_for_state(state: str, axes: GovernorAxes) -> str:
    """Return concrete, actionable operator guidance for the current state."""
    if state == "HANDOFF_READY":
        return (
            "Context or error saturation reached handoff threshold. "
            "Call autobot_handoff_brief and roll over to a fresh session or focused subagent."
        )
    if state == "DRIFTING":
        reasons: list[str] = []
        if axes.context_pressure >= 0.55:
            reasons.append("high context pressure")
        if axes.error_streak_score >= 0.40:
            reasons.append("consecutive tool failures")
        if axes.tool_churn >= 0.65:
            reasons.append("repeated tool churn")
        if axes.focus_entropy >= 0.80:
            reasons.append("broad tool dispersion")
        if axes.compaction_burn >= 0.30:
            reasons.append("compaction burn")
        detail = ", ".join(reasons) if reasons else "elevated composite load"
        return (
            f"Session is drifting ({detail}). Narrow scope, verify root cause before retrying, "
            "or call autobot_handoff_brief if context keeps growing."
        )
    if state == "FOCUSED":
        return "Session load is healthy and active. Continue current execution plan."
    return "Session load is minimal. Plenty of context headroom available."


def format_nudge_context(
    *,
    state: str,
    axes: GovernorAxes,
    consecutive_errors: int,
    compaction_count: int,
) -> str:
    """Build a compact (<=400 char) XML hint injected on pre_llm_call when auto_nudge=true."""
    clean_state = state if state in STATES else "DRIFTING"
    pct = int(round(clamp01(axes.context_pressure) * 100))
    safe_errs = _safe_int(consecutive_errors, 0, 0, 1_000_000)
    safe_comps = _safe_int(compaction_count, 0, 0, 1_000_000)
    if clean_state == "HANDOFF_READY":
        advice = "Handoff recommended: call autobot_handoff_brief before continuing."
    else:
        advice = "Session drifting: tighten tool scope or call autobot_handoff_brief."
    text = (
        f'<autobot_governor state="{clean_state}" score="{clamp01(axes.composite_score):.2f}" '
        f'ctx="{pct}%" entropy="{clamp01(axes.focus_entropy):.2f}" churn="{clamp01(axes.tool_churn):.2f}" '
        f'err_streak="{safe_errs}" compactions="{safe_comps}">'
        f"{advice}</autobot_governor>"
    )
    if len(text) <= 400:
        return text
    closing = "</autobot_governor>"
    return text[: 400 - len(closing)] + closing
