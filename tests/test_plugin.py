"""Comprehensive unit, mathematical, hook, persistence, security, and contract tests
for the Hermes AutoBot Governor plugin.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import sqlite3
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_plugin():
    mod_name = "autobot_governor_plugin"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(
        mod_name,
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


plugin = _load_plugin()
gmath = sys.modules["autobot_governor_plugin.governor_math"]
schemas = plugin.schemas
tools = plugin.tools


class FakeContext:
    """Full Hermes PluginContext double for testing host-safe registration and runtime."""

    def __init__(self, config: dict[str, Any] | None = None, *, redact_marker: str = "[CTX_REDACTED]"):
        self.config = dict(config or {})
        self.redact_marker = redact_marker
        self.tools: dict[str, dict[str, Any]] = {}
        self.hooks: dict[str, list[Any]] = {}
        self.commands: dict[str, dict[str, Any]] = {}
        self.skills: dict[str, Path] = {}
        self.unload_callbacks: list[Any] = []
        self.redact_calls: list[tuple[str, bool]] = []

    def get_config(self, key: str, default: Any = None) -> Any:
        return self.config.get(key, default)

    def register_tool(self, *, name: str, toolset: str, schema: dict[str, Any], handler: Any) -> None:
        self.tools[name] = {"toolset": toolset, "schema": schema, "handler": handler}

    def register_hook(self, hook_name: str, callback: Any) -> None:
        self.hooks.setdefault(hook_name, []).append(callback)

    def register_command(
        self,
        *,
        name: str,
        handler: Any,
        description: str = "",
        args_hint: str = "",
    ) -> None:
        self.commands[name] = {
            "handler": handler,
            "description": description,
            "args_hint": args_hint,
        }

    def register_skill(self, name: str, path: Path) -> None:
        self.skills[name] = Path(path)

    def on_unload(self, callback: Any) -> None:
        self.unload_callbacks.append(callback)

    def redact_text(self, text: str, *, force: bool = False) -> str:
        self.redact_calls.append((text, force))
        return text.replace("CUSTOM_SECRET_VALUE", self.redact_marker)


class MinimalContext:
    """Bare-minimum PluginContext stub lacking optional methods."""

    def __init__(self):
        self.tools: list[str] = []
        self.hooks: list[str] = []

    def register_tool(self, *, name: str, toolset: str, schema: dict[str, Any], handler: Any) -> None:
        del toolset, schema, handler
        self.tools.append(name)

    def register_hook(self, hook_name: str, callback: Any) -> None:
        del callback
        self.hooks.append(hook_name)


@pytest.fixture(autouse=True)
def isolated_hermes_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate HERMES_HOME per test and ensure clean context teardown."""
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    tools.bind_context(None)
    yield home
    tools.bind_context(None)


def _parse_manifest_simple(path: Path) -> dict[str, Any]:
    """Stdlib parser for top-level scalar/list fields and config_schema keys in plugin.yaml."""
    text = path.read_text(encoding="utf-8")
    out: dict[str, Any] = {}
    current_list: str | None = None
    in_config_schema = False
    config_keys: list[str] = []

    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith(" "):
            current_list = None
            in_config_schema = False
            key, _, val = line.partition(":")
            key = key.strip()
            val = val.strip()
            if key == "config_schema":
                in_config_schema = True
                out[key] = config_keys
            elif val == "[]":
                out[key] = []
            elif val == "":
                out[key] = []
                current_list = key
            else:
                out[key] = val.strip('"').strip("'")
        elif current_list is not None and line.lstrip().startswith("- "):
            out[current_list].append(line.lstrip()[2:].strip().strip('"').strip("'"))
        elif in_config_schema and line.startswith("  ") and not line.startswith("    "):
            ck = line.strip().rstrip(":")
            if ck:
                config_keys.append(ck)
    return out


# ── 1. Mathematical Verification (Shannon Entropy, Churn, Schmitt-Trigger) ──


def test_shannon_entropy_zero_for_empty_and_single_tool():
    assert gmath.compute_focus_entropy([]) == 0.0
    assert gmath.compute_focus_entropy(["read_file"]) == 0.0
    assert gmath.compute_focus_entropy(["bash"] * 12) == 0.0
    assert gmath.compute_focus_entropy(["", "   "]) == 0.0


def test_shannon_entropy_one_for_uniform_distributions():
    assert gmath.compute_focus_entropy(["a", "b"]) == 1.0
    assert gmath.compute_focus_entropy(["a", "b", "c", "d"]) == 1.0
    assert gmath.compute_focus_entropy(["t1", "t2", "t3", "t4"] * 3) == 1.0


def test_shannon_entropy_matches_exact_skewed_formula():
    expected = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25)) / math.log2(2)
    observed = gmath.compute_focus_entropy(["a", "a", "a", "b"])
    assert math.isclose(observed, round(expected, 4), abs_tol=1e-4)


def test_shannon_entropy_respects_rolling_window():
    # Old diverse history is pushed out by 20 identical recent calls -> entropy drops to 0.0
    history = [f"tool_{i}" for i in range(15)] + ["terminal"] * 20
    assert gmath.compute_focus_entropy(history) == 0.0


def test_tool_churn_bounds_and_last_10_window():
    assert gmath.compute_tool_churn([]) == 0.0
    assert gmath.compute_tool_churn(["a"]) == 0.0
    assert gmath.compute_tool_churn([f"t{i}" for i in range(10)]) == 0.0
    assert gmath.compute_tool_churn(["terminal"] * 10) == 1.0
    # 4 calls with 2 unique -> (4 - 2) / (4 - 1) = 0.6667
    assert math.isclose(gmath.compute_tool_churn(["a", "a", "b", "b"]), 0.6667, abs_tol=1e-4)
    # Old identical calls pushed out of last-10 window by 10 distinct calls -> churn 0.0
    seq = ["bash"] * 10 + [f"unique_{i}" for i in range(10)]
    assert gmath.compute_tool_churn(seq) == 0.0


def test_context_pressure_error_streak_and_compaction_burn():
    assert gmath.compute_context_pressure(0, 200_000) == 0.0
    assert gmath.compute_context_pressure(100_000, 200_000) == 0.5
    assert gmath.compute_context_pressure(350_000, 200_000) == 1.0

    assert gmath.compute_error_streak_score(0) == 0.0
    assert gmath.compute_error_streak_score(2) == 0.4
    assert gmath.compute_error_streak_score(5) == 1.0
    assert gmath.compute_error_streak_score(12) == 1.0

    assert gmath.compute_compaction_burn(0, 0, 200_000) == 0.0
    assert math.isclose(gmath.compute_compaction_burn(1, 100_000, 200_000), 0.375, abs_tol=1e-4)
    assert gmath.compute_compaction_burn(4, 200_000, 200_000) == 1.0


def test_schmitt_trigger_no_chatter_around_drift_threshold():
    cfg = gmath.GovernorConfig(drift_threshold=0.62, handoff_threshold=0.80, hysteresis_margin=0.06)
    state = "CALM"
    # Climb to DRIFTING
    state = gmath.schmitt_next_state(state, 0.30, cfg)
    assert state == "FOCUSED"
    state = gmath.schmitt_next_state(state, 0.62, cfg)
    assert state == "DRIFTING"

    # Oscillate within hold band [0.56, 0.62): must remain DRIFTING with zero chatter
    for score in (0.61, 0.58, 0.63, 0.56, 0.60, 0.57, 0.619):
        state = gmath.schmitt_next_state(state, score, cfg)
        assert state == "DRIFTING", f"unexpected chatter at score={score}"

    # Drop strictly below release threshold (0.56) -> releases cleanly to FOCUSED
    state = gmath.schmitt_next_state(state, 0.559, cfg)
    assert state == "FOCUSED"

    # Oscillate below drift_threshold (0.62): must stay FOCUSED (no premature re-entry)
    for score in (0.57, 0.60, 0.615):
        state = gmath.schmitt_next_state(state, score, cfg)
        assert state == "FOCUSED"


def test_schmitt_trigger_no_chatter_around_handoff_threshold():
    cfg = gmath.GovernorConfig(drift_threshold=0.62, handoff_threshold=0.80, hysteresis_margin=0.06)
    state = gmath.schmitt_next_state("DRIFTING", 0.80, cfg)
    assert state == "HANDOFF_READY"

    # Hold band [0.74, 0.80): must remain HANDOFF_READY
    for score in (0.79, 0.76, 0.74, 0.785):
        state = gmath.schmitt_next_state(state, score, cfg)
        assert state == "HANDOFF_READY"

    # Release below 0.74 -> steps down to DRIFTING
    state = gmath.schmitt_next_state(state, 0.73, cfg)
    assert state == "DRIFTING"


def test_schmitt_trigger_immediate_escalation_and_full_release():
    cfg = gmath.GovernorConfig()
    # Direct jump from CALM to 0.85 escalates immediately to HANDOFF_READY
    assert gmath.schmitt_next_state("CALM", 0.85, cfg) == "HANDOFF_READY"
    # Direct drop from HANDOFF_READY to 0.02 returns cleanly to CALM
    assert gmath.schmitt_next_state("HANDOFF_READY", 0.02, cfg) == "CALM"


def test_config_validation_clamping_and_ordering():
    # Inverted drift > handoff and bogus types must clamp safely without raising
    cfg = gmath.GovernorConfig.from_mapping(
        {
            "context_window_tokens": True,  # bool ignored -> default 200000
            "drift_threshold": 0.85,
            "handoff_threshold": 0.70,  # inverted -> bumped to >= drift + 0.05
            "hysteresis_margin": float("nan"),
            "auto_nudge": "true",
        }
    )
    assert cfg.context_window_tokens == 200_000
    assert cfg.handoff_threshold >= cfg.drift_threshold + 0.05
    assert cfg.hysteresis_margin == gmath.DEFAULT_HYSTERESIS_MARGIN
    assert cfg.auto_nudge is True


def test_format_nudge_context_always_under_400_chars():
    axes = gmath.GovernorAxes(0.92, 0.88, 0.77, 1.0, 0.90, 0.92)
    msg = gmath.format_nudge_context(
        state="HANDOFF_READY",
        axes=axes,
        consecutive_errors=99,
        compaction_count=12,
    )
    assert len(msg) <= 400
    assert msg.startswith("<autobot_governor ")
    assert msg.endswith("</autobot_governor>")
    assert 'state="HANDOFF_READY"' in msg


# ── 2. Registration, Minimal Stubs, and Manifest Contract Parity ───────────


def test_register_and_manifest_contract_parity():
    manifest = _parse_manifest_simple(ROOT / "plugin.yaml")
    assert manifest["name"] == "autobot-governor"
    assert manifest["version"] == "1.0.0"
    assert manifest["manifest_version"] == "2"
    assert manifest["api_version"] == "1"
    assert manifest["license"] == "MIT"
    assert "provides_middleware" not in manifest

    ctx = FakeContext()
    plugin.register(ctx)

    # Registered tools match provides_tools verbatim
    assert sorted(ctx.tools.keys()) == sorted(manifest["provides_tools"])
    for meta in ctx.tools.values():
        assert meta["toolset"] == "autobot_governor"

    # Registered hooks match provides_hooks verbatim
    assert sorted(ctx.hooks.keys()) == sorted(manifest["provides_hooks"])

    # Config schema keys match GovernorConfig
    assert sorted(manifest["config_schema"]) == sorted(
        [
            "context_window_tokens",
            "drift_threshold",
            "handoff_threshold",
            "hysteresis_margin",
            "auto_nudge",
        ]
    )

    # Slash command and skill registered
    assert "autobot" in ctx.commands
    assert "autobot-governor" in ctx.skills
    assert ctx.skills["autobot-governor"].is_file()

    # Unload callback clears bound context
    assert len(ctx.unload_callbacks) == 1
    ctx.unload_callbacks[0]()
    assert tools._CTX is None


def test_register_works_with_minimal_stub_ctx():
    stub = MinimalContext()
    plugin.register(stub)
    assert len(stub.tools) == 4
    assert len(stub.hooks) == 6


def test_tool_schemas_match_registered_names():
    for schema_obj in (
        schemas.GOVERNOR_STATUS,
        schemas.HANDOFF_BRIEF,
        schemas.FOCUS_HISTORY,
        schemas.GOVERNOR_RESET,
    ):
        assert isinstance(schema_obj["name"], str) and schema_obj["name"]
        assert schema_obj["parameters"]["type"] == "object"


# ── 3. SQLite WAL Persistence & Hook Callbacks ─────────────────────────────


def test_sqlite_wal_location_and_no_writes_to_plugin_dir(isolated_hermes_home: Path):
    before_plugin_files = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if "__pycache__" not in p.parts)
    tools.on_session_start(session_id="wal-check", model="hermes-test", platform="cli")

    db_file = isolated_hermes_home / "plugin-data" / "autobot-governor" / "governor.db"
    assert db_file.is_file()

    conn = sqlite3.connect(str(db_file))
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    finally:
        conn.close()
    assert str(mode).lower() == "wal"

    after_plugin_files = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if "__pycache__" not in p.parts)
    assert before_plugin_files == after_plugin_files


def test_on_session_start_initializes_and_resets_session():
    tools.on_session_start(session_id="sess-reset-me", model="m1", platform="cli")
    tools.post_api_request(session_id="sess-reset-me", approx_input_tokens=150_000, max_tokens=4096)
    st1 = json.loads(tools.governor_status({"session_id": "sess-reset-me"}))
    assert st1["tokens"]["approx_input_tokens"] == 150_000
    assert st1["state"] == "DRIFTING"

    # Re-starting same session resets counters cleanly
    tools.on_session_start(session_id="sess-reset-me", model="m2", platform="gateway")
    st2 = json.loads(tools.governor_status({"session_id": "sess-reset-me"}))
    assert st2["tokens"]["approx_input_tokens"] == 0
    assert st2["state"] == "CALM"
    assert st2["model"] == "m2"
    assert st2["platform"] == "gateway"


def test_post_tool_call_error_heuristics_and_streak():
    sid = "sess-tools"
    tools.on_session_start(session_id=sid)

    # 1: JSON {"ok": false}
    tools.post_tool_call(
        session_id=sid,
        tool_name="terminal",
        result=json.dumps({"ok": False, "error": {"code": "exit_1", "message": "command failed"}}),
        duration_ms=42.5,
    )
    # 2: explicit status="error"
    tools.post_tool_call(
        session_id=sid,
        tool_name="terminal",
        status="error",
        error_type="TimeoutError",
        error_message="timed out",
        duration_ms=500.0,
    )
    # 3: plain text Error prefix
    tools.post_tool_call(
        session_id=sid,
        tool_name="patch_file",
        result="Error: hunk did not apply",
        duration_ms=12.0,
    )
    st_err = json.loads(tools.governor_status({"session_id": sid}))
    assert st_err["tools"]["total_calls"] == 3
    assert st_err["tools"]["error_calls"] == 3
    assert st_err["tools"]["consecutive_errors"] == 3
    assert st_err["tools"]["max_consecutive_errors"] == 3
    assert math.isclose(st_err["axes"]["error_streak_score"], 0.6, abs_tol=1e-4)

    # 4: successful tool call resets consecutive_errors to 0, preserves max
    tools.post_tool_call(
        session_id=sid,
        tool_name="read_file",
        status="ok",
        result=json.dumps({"ok": True, "lines": 20}),
        duration_ms=4.0,
    )
    st_ok = json.loads(tools.governor_status({"session_id": sid}))
    assert st_ok["tools"]["total_calls"] == 4
    assert st_ok["tools"]["error_calls"] == 3
    assert st_ok["tools"]["consecutive_errors"] == 0
    assert st_ok["tools"]["max_consecutive_errors"] == 3
    assert st_ok["axes"]["error_streak_score"] == 0.0


def test_post_api_request_tracks_tokens_usage_and_burn_velocity():
    sid = "sess-api"
    tools.on_session_start(session_id=sid)

    tools.post_api_request(
        session_id=sid,
        approx_input_tokens=20_000,
        max_tokens=8192,
        api_call_count=1,
        usage={"prompt_tokens": 20_000, "completion_tokens": 500},
    )
    tools.post_api_request(
        session_id=sid,
        approx_input_tokens=50_000,
        max_tokens=8192,
        api_call_count=2,
        usage={"input_tokens": 50_000, "output_tokens": 1_000},
    )
    st = json.loads(tools.governor_status({"session_id": sid}))
    tok = st["tokens"]
    assert tok["approx_input_tokens"] == 50_000
    assert tok["max_tokens"] == 8192
    assert tok["api_call_count"] == 2
    assert tok["total_input_tokens"] == 70_000
    assert tok["total_output_tokens"] == 1_500
    # Deltas: 20_000 and 30_000 -> avg 25_000.0 tokens/call
    assert tok["token_burn_velocity"] == 25_000.0
    # Remaining: 150_000 / 25_000 = 6 calls
    assert tok["estimated_calls_remaining"] == 6


def test_post_compaction_updates_counts_and_context_pressure():
    sid = "sess-compact"
    tools.on_session_start(session_id=sid)
    tools.post_api_request(session_id=sid, approx_input_tokens=170_000)

    before_st = json.loads(tools.governor_status({"session_id": sid}))
    assert before_st["state"] == "HANDOFF_READY"

    tools.post_compaction(
        session_id=sid,
        before_tokens=170_000,
        after_tokens=40_000,
        messages_removed=34,
        kind="auto",
        reason="context_limit",
    )
    after_st = json.loads(tools.governor_status({"session_id": sid}))
    assert after_st["compactions"]["count"] == 1
    assert after_st["compactions"]["tokens_dropped"] == 130_000
    assert after_st["compactions"]["last_before_tokens"] == 170_000
    assert after_st["compactions"]["last_after_tokens"] == 40_000
    assert after_st["tokens"]["approx_input_tokens"] == 40_000
    assert after_st["axes"]["compaction_burn"] > 0.30
    assert after_st["state"] == "FOCUSED"


def test_pre_llm_call_default_auto_nudge_false_returns_none():
    ctx = FakeContext({"auto_nudge": False})
    plugin.register(ctx)
    sid = "sess-quiet"
    tools.on_session_start(session_id=sid)
    tools.post_api_request(session_id=sid, approx_input_tokens=180_000)

    result = tools.pre_llm_call(session_id=sid, user_message="keep going")
    assert result is None


def test_pre_llm_call_auto_nudge_true_emits_compact_context_and_never_blocks():
    ctx = FakeContext({"auto_nudge": True})
    plugin.register(ctx)
    sid = "sess-nudge"
    tools.on_session_start(session_id=sid)

    # CALM -> None
    assert tools.pre_llm_call(session_id=sid) is None

    # FOCUSED -> None
    tools.post_api_request(session_id=sid, approx_input_tokens=50_000)
    assert tools.pre_llm_call(session_id=sid) is None

    # DRIFTING -> compact XML context
    tools.post_api_request(session_id=sid, approx_input_tokens=130_000)
    drift_res = tools.pre_llm_call(session_id=sid)
    assert isinstance(drift_res, dict)
    assert "action" not in drift_res
    assert "context" in drift_res
    assert len(drift_res["context"]) <= 400
    assert 'state="DRIFTING"' in drift_res["context"]

    # HANDOFF_READY -> compact XML context
    tools.post_api_request(session_id=sid, approx_input_tokens=175_000)
    handoff_res = tools.pre_llm_call(session_id=sid)
    assert isinstance(handoff_res, dict)
    assert "action" not in handoff_res
    assert len(handoff_res["context"]) <= 400
    assert 'state="HANDOFF_READY"' in handoff_res["context"]

    st = json.loads(tools.governor_status({"session_id": sid}))
    assert st["nudge_count"] == 2


def test_on_session_end_records_final_state_and_timestamp():
    sid = "sess-end"
    tools.on_session_start(session_id=sid)
    tools.post_api_request(session_id=sid, approx_input_tokens=60_000)
    tools.on_session_end(session_id=sid, completed=True, reason="user_finished")

    st = json.loads(tools.governor_status({"session_id": sid}))
    assert st["status"] == "ended"
    assert st["state"] == "FOCUSED"
    assert st["ended_at"] is not None and st["ended_at"].endswith("Z")


def test_hooks_accept_unknown_kwargs_and_are_fail_open(isolated_hermes_home: Path):
    # Extra additive Hermes fields must never fail
    assert tools.on_session_start(session_id="extra", future_field={"nested": 1}) is None
    assert tools.post_tool_call(session_id="extra", tool_name="t", unknown_v2=True) is None
    assert tools.post_api_request(session_id="extra", approx_input_tokens=1000, trace_id="abc") is None
    assert tools.post_compaction(session_id="extra", before_tokens=1000, after_tokens=500, extra=9) is None
    assert tools.pre_llm_call(session_id="extra", telemetry_schema_version="hermes.observer.v1") is None
    assert tools.on_session_end(session_id="extra", interrupted=False, extra_meta="ok") is None

    # Even if storage path is poisoned with a symlink, hooks fail open without raising
    target = isolated_hermes_home / "plugin-data" / "autobot-governor" / "governor.db"
    target.unlink()
    decoy = isolated_hermes_home / "decoy.db"
    decoy.write_text("", encoding="utf-8")
    target.symlink_to(decoy)

    assert tools.pre_llm_call(session_id="extra") is None
    assert tools.post_tool_call(session_id="extra", tool_name="bash") is None


def test_concurrent_hook_writes_are_thread_safe():
    sid = "sess-concurrent"
    tools.on_session_start(session_id=sid)
    errors: list[Exception] = []

    def worker(worker_id: int) -> None:
        try:
            for i in range(10):
                tools.post_tool_call(
                    session_id=sid,
                    tool_name=f"tool_{worker_id}",
                    status="ok",
                    duration_ms=float(i),
                )
                tools.post_api_request(
                    session_id=sid,
                    approx_input_tokens=1000 * (worker_id + 1),
                    usage={"input_tokens": 100, "output_tokens": 20},
                )
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(idx,)) for idx in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    st = json.loads(tools.governor_status({"session_id": sid}))
    assert st["tools"]["total_calls"] == 40
    assert st["tokens"]["api_call_count"] == 40


# ── 4. Tools, Redaction, Error Handling, and Security ──────────────────────


def test_status_tool_idle_and_missing_explicit_session():
    idle = json.loads(tools.governor_status({}))
    assert idle["ok"] is True
    assert idle["has_session"] is False
    assert idle["state"] == "CALM"

    missing = json.loads(tools.governor_status({"session_id": "does-not-exist"}))
    assert missing["ok"] is False
    assert missing["error"]["code"] == "session_not_found"


def test_handoff_brief_redacts_secrets_via_ctx_and_fallback():
    ctx = FakeContext()
    plugin.register(ctx)
    sid = "sess-redact"
    tools.on_session_start(session_id=sid)

    # Assemble synthetic secrets via concatenation so no raw secret literal sits in source
    synth_openai = "sk-" + "test9876543210abcdef9876"
    synth_gh = "ghp_" + "AbCdEfGhIjKlMnOpQrStUvWx"
    synth_aws = "AK" + "IAIOSFODNN7EXAMPLE"
    synth_url = "https://admin:" + "supersecretpass@internal.example/api"
    synth_bearer = "Bearer " + "eyJhbGciOiJIUzI1NiJ9.payload.sig"
    synth_pem = (
        "-----BEGIN " + "RSA PRIVATE KEY-----\n"
        "MIIEowIBAAKCAQEAtestpayload\n"
        "-----END " + "RSA PRIVATE KEY-----"
    )
    synth_home = "/home/" + "alice/projects/secret-repo"

    tools.post_api_request(session_id=sid, approx_input_tokens=165_000)
    tools.post_tool_call(
        session_id=sid,
        tool_name="http_fetch",
        status="error",
        error_message=f"failed auth {synth_bearer} token={synth_openai} url={synth_url} path={synth_home}",
    )
    tools.post_tool_call(session_id=sid, tool_name="read_file", status="ok")

    res = json.loads(
        tools.handoff_brief(
            {
                "session_id": sid,
                "goal": f"Rotate CUSTOM_SECRET_VALUE and inspect {synth_gh} and {synth_aws}",
                "open_items": [f"Remove leaked key {synth_pem} from {synth_home}"],
            }
        )
    )
    assert res["ok"] is True
    assert res["redacted"] is True
    assert len(ctx.redact_calls) > 0
    assert all(force is True for _, force in ctx.redact_calls)

    serialized = json.dumps(res)
    for secret in (
        synth_openai,
        synth_gh,
        synth_aws,
        "supersecretpass",
        "eyJhbGciOiJIUzI1NiJ9",
        "MIIEowIBAAKCAQEA",
        "CUSTOM_SECRET_VALUE",
        "/home/" + "alice",
    ):
        assert secret not in serialized, f"leaked sensitive string: {secret}"

    assert "[CTX_REDACTED]" in serialized
    assert "## Top Tools Used" in res["markdown"]
    assert "## Error Hotspots" in res["markdown"]
    assert "## Next-Session Starting Checklist" in res["markdown"]
    assert res["summary"]["top_tools"][0]["tool"] in {"http_fetch", "read_file"}
    assert res["summary"]["error_hotspots"][0]["tool"] == "http_fetch"


def test_focus_history_filtering_and_limit_validation():
    tools.on_session_start(session_id="s-one")
    tools.post_api_request(session_id="s-one", approx_input_tokens=130_000)  # CALM -> DRIFTING
    tools.on_session_start(session_id="s-two")
    tools.post_api_request(session_id="s-two", approx_input_tokens=175_000)  # CALM -> HANDOFF_READY

    hist = json.loads(tools.focus_history({"limit": 10}))
    assert hist["ok"] is True
    assert hist["session_count"] == 2
    assert hist["transition_count"] >= 2

    filtered = json.loads(tools.focus_history({"limit": 5, "session_id": "s-one"}))
    assert filtered["ok"] is True
    assert filtered["session_count"] == 1
    assert all(tr["session_id"] == "s-one" for tr in filtered["transitions"])

    no_trans = json.loads(tools.focus_history({"limit": 5, "include_transitions": False}))
    assert no_trans["ok"] is True
    assert no_trans["transition_count"] == 0

    for bad_limit in (0, 51, -1, True, "10"):
        err = json.loads(tools.focus_history({"limit": bad_limit}))
        assert err["ok"] is False
        assert err["error"]["code"] == "bad_argument"


def test_governor_reset_single_and_all_confirmation_guard():
    tools.on_session_start(session_id="s-a")
    tools.post_api_request(session_id="s-a", approx_input_tokens=140_000)
    tools.on_session_start(session_id="s-b")
    tools.post_api_request(session_id="s-b", approx_input_tokens=140_000)

    # Reset all without confirm=true must be refused
    refused = json.loads(tools.governor_reset({"session_id": "all"}))
    assert refused["ok"] is False
    assert refused["error"]["code"] == "confirmation_required"

    # Reset single session succeeds without deleting s-b
    one = json.loads(tools.governor_reset({"session_id": "s-a"}))
    assert one["ok"] is True
    assert one["scope"] == "session"
    assert one["existed"] is True
    assert one["sessions_cleared"] == 1
    assert json.loads(tools.governor_status({"session_id": "s-b"}))["ok"] is True

    # Reset all with confirm=true clears remaining sessions
    wipe = json.loads(tools.governor_reset({"session_id": "all", "confirm": True}))
    assert wipe["ok"] is True
    assert wipe["scope"] == "all"
    assert wipe["sessions_cleared"] == 1


def test_malformed_arguments_return_json_errors_and_never_raise():
    assert json.loads(tools.governor_status("not-a-dict"))["error"]["code"] == "bad_argument"  # type: ignore[arg-type]
    assert json.loads(tools.governor_status({"session_id": "bad\x00id"}))["error"]["code"] == "bad_argument"
    assert json.loads(tools.governor_status({"session_id": "x" * 129}))["error"]["code"] == "bad_argument"

    assert json.loads(tools.handoff_brief(["bad"]))["error"]["code"] == "bad_argument"  # type: ignore[arg-type]
    assert json.loads(tools.handoff_brief({"goal": 123}))["error"]["code"] == "bad_argument"
    assert json.loads(tools.handoff_brief({"open_items": [1, 2]}))["error"]["code"] == "bad_argument"
    assert json.loads(tools.handoff_brief({"top_tools_limit": 0}))["error"]["code"] == "bad_argument"
    assert json.loads(tools.handoff_brief({}))["error"]["code"] == "no_active_session"

    assert json.loads(tools.focus_history({"include_transitions": "yes"}))["error"]["code"] == "bad_argument"
    assert json.loads(tools.governor_reset({}))["error"]["code"] == "bad_argument"
    assert json.loads(tools.governor_reset({"session_id": "all", "confirm": "yes"}))["error"]["code"] == "bad_argument"


def test_symlinked_storage_is_refused(isolated_hermes_home: Path):
    target_dir = isolated_hermes_home / "plugin-data" / "autobot-governor"
    target_dir.mkdir(parents=True, exist_ok=True)
    decoy = isolated_hermes_home / "outside.db"
    decoy.write_text("", encoding="utf-8")
    (target_dir / "governor.db").symlink_to(decoy)

    res = json.loads(tools.governor_status({}))
    assert res["ok"] is False
    assert res["error"]["code"] == "storage_refused"


# ── 5. Slash Command (/autobot) ────────────────────────────────────────────


def test_slash_command_subcommands_and_injected_session_id():
    assert "AutoBot Governor commands:" in tools.slash_command("help")
    assert "CALM" in tools.slash_command("status")

    tools.on_session_start(session_id="slash-1")
    tools.post_api_request(session_id="slash-1", approx_input_tokens=165_000)
    tools.post_tool_call(session_id="slash-1", tool_name="terminal", status="ok")

    status_out = tools.slash_command("", session_id="slash-1")
    assert "slash-1" in status_out
    assert "HANDOFF_READY" in status_out

    brief_out = tools.slash_command("brief", session_id="slash-1")
    assert "# AutoBot Governor Handoff Brief" in brief_out
    assert "slash-1" in brief_out

    hist_out = tools.slash_command("history 5")
    assert "slash-1" in hist_out
    assert "Recent Transitions:" in hist_out

    assert "confirm=true" in tools.slash_command("reset all")
    reset_one = tools.slash_command("reset slash-1")
    assert "sessions_cleared=1" in reset_one

    tools.on_session_start(session_id="slash-2")
    reset_all = tools.slash_command("reset all --confirm")
    assert "reset (all)" in reset_all

    unknown = tools.slash_command("bogus")
    assert "Unknown subcommand" in unknown


# ── 6. Static Host-Isolation & Zero-Third-Party-Dependency Contract ────────


def test_plugin_sources_stay_host_safe_and_stdlib_only():
    forbidden_calls = {"register_cli_command", "post_message", "fork_session"}
    stdlib = set(sys.stdlib_module_names)
    allowed_optional_hermes = {"hermes_constants"}

    for py_file in (ROOT / "__init__.py", ROOT / "governor_math.py", ROOT / "schemas.py", ROOT / "tools.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_calls:
                pytest.fail(f"{py_file.name} calls host-unsafe ctx.{node.attr}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in stdlib or top in allowed_optional_hermes, f"third-party import: {top}"
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                assert top in stdlib or top in allowed_optional_hermes, f"third-party import: {top}"


# ── 7. Adversarial Hardening & Hermes Runtime Contract Regressions ─────────


def test_direct_governor_config_and_math_edge_cases():
    cfg = gmath.GovernorConfig(
        context_window_tokens=-500,
        drift_threshold=float("nan"),
        handoff_threshold=float("-inf"),
        hysteresis_margin=float("inf"),
        auto_nudge="yes",  # type: ignore[arg-type]
    )
    assert cfg.context_window_tokens == 1024
    assert cfg.drift_threshold == gmath.DEFAULT_DRIFT_THRESHOLD
    assert cfg.handoff_threshold == gmath.DEFAULT_HANDOFF_THRESHOLD
    assert cfg.hysteresis_margin == gmath.DEFAULT_HYSTERESIS_MARGIN
    assert cfg.auto_nudge is True

    inv = gmath.GovernorConfig(drift_threshold=0.90, handoff_threshold=0.40, hysteresis_margin=0.99)
    assert inv.handoff_threshold >= round(inv.drift_threshold + 0.05, 4)
    assert 0.01 <= inv.hysteresis_margin <= round(inv.drift_threshold - 0.08, 4)

    for bad_score in (float("nan"), float("inf"), float("-inf"), -10.0, True):
        nxt = gmath.schmitt_next_state("UNKNOWN_STATE", bad_score, cfg)  # type: ignore[arg-type]
        assert nxt in gmath.STATES

    assert gmath.compute_focus_entropy(["a", "b"], window=0) == 0.0
    assert gmath.compute_focus_entropy(["a", "b"], window=-5) == 0.0
    assert gmath.compute_focus_entropy("not-a-list") == 0.0  # type: ignore[arg-type]
    assert gmath.compute_tool_churn(["a", "a"], window=0) == 0.0
    assert gmath.compute_tool_churn(["a", "a"], window=-1) == 0.0
    assert gmath.compute_context_pressure(None, 200_000) == 0.0  # type: ignore[arg-type]
    assert gmath.compute_context_pressure(True, 200_000) == 0.0  # type: ignore[arg-type]
    assert gmath.compute_error_streak_score(float("nan")) == 0.0  # type: ignore[arg-type]
    assert gmath.compute_compaction_burn(float("inf"), 1000, 200_000) == 0.0  # type: ignore[arg-type]


def test_post_api_request_canonical_usage_prompt_cache_and_context_length():
    sid = "sess-canonical-cache"
    tools.on_session_start(session_id=sid, model="claude-sonnet-4-6", platform="cli")

    # Real Hermes post_api_request omits approx_input_tokens and passes CanonicalUsage + context_length
    tools.post_api_request(
        session_id=sid,
        model="claude-sonnet-4-6",
        platform="cli",
        api_call_count=1,
        context_length=128_000,
        usage={
            "input_tokens": 120,
            "cache_read_tokens": 100_000,
            "cache_write_tokens": 8_000,
            "prompt_tokens": 108_120,
            "output_tokens": 640,
            "total_tokens": 108_760,
        },
    )
    st = json.loads(tools.governor_status({"session_id": sid}))
    assert st["ok"] is True
    assert st["tokens"]["approx_input_tokens"] == 108_120
    assert st["tokens"]["context_window_tokens"] == 128_000
    assert st["tokens"]["total_output_tokens"] == 640
    assert math.isclose(st["axes"]["context_pressure"], round(108_120 / 128_000, 4), abs_tol=1e-4)
    assert st["state"] == "HANDOFF_READY"

    # Anthropic raw usage without prompt_tokens must still include cached tokens
    sid2 = "sess-anthropic-raw"
    tools.on_session_start(session_id=sid2)
    tools.post_api_request(
        session_id=sid2,
        usage={
            "input_tokens": 100,
            "cache_read_input_tokens": 80_000,
            "cache_creation_input_tokens": 5_000,
            "output_tokens": 300,
        },
    )
    st2 = json.loads(tools.governor_status({"session_id": sid2}))
    assert st2["tokens"]["approx_input_tokens"] == 85_100

    # Explicit user context_window_tokens config takes precedence over reported context_length
    ctx = FakeContext({"context_window_tokens": 250_000})
    plugin.register(ctx)
    st_override = json.loads(tools.governor_status({"session_id": sid}))
    assert st_override["tokens"]["context_window_tokens"] == 250_000


def test_multi_turn_on_session_end_and_reactivation():
    sid = "sess-multiturn"
    tools.on_session_start(session_id=sid, model="gpt-5", platform="cli")
    tools.post_api_request(session_id=sid, usage={"prompt_tokens": 40_000, "output_tokens": 400})

    # Real Hermes on_session_end passes turn_exit_reason, failed, interrupted, completed
    tools.on_session_end(
        session_id=sid,
        completed=False,
        failed=True,
        interrupted=False,
        turn_exit_reason="provider_timeout",
        model="gpt-5",
        platform="cli",
    )
    ended = json.loads(tools.governor_status({"session_id": sid}))
    assert ended["status"] == "ended"
    assert ended["last_end_reason"] == "provider_timeout"
    assert ended["ended_at"] is not None

    # Turn 2 on the same session reactivates status='active' and clears ended_at
    tools.pre_llm_call(session_id=sid, model="gpt-5", platform="cli")
    active = json.loads(tools.governor_status({"session_id": sid}))
    assert active["status"] == "active"
    assert active["ended_at"] is None

    # Explicit failed=True with no reason/turn_exit_reason records 'failed'
    tools.on_session_end(session_id=sid, completed=False, failed=True)
    failed = json.loads(tools.governor_status({"session_id": sid}))
    assert failed["last_end_reason"] == "failed"


def test_post_compaction_rotation_carries_over_old_session_id():
    tools.on_session_start(session_id="sess-orig", model="claude-opus", platform="gateway")
    tools.post_api_request(
        session_id="sess-orig",
        context_length=128_000,
        usage={"prompt_tokens": 110_000, "output_tokens": 500},
    )
    tools.post_compaction(
        session_id="sess-orig",
        before_tokens=110_000,
        after_tokens=50_000,
    )

    # Rotating compaction moves to sess-rot while referencing old_session_id='sess-orig'
    tools.post_compaction(
        session_id="sess-rot",
        old_session_id="sess-orig",
        before_tokens=105_000,
        after_tokens=30_000,
        kind="summarize",
        reason="auto",
    )

    rot = json.loads(tools.governor_status({"session_id": "sess-rot"}))
    orig = json.loads(tools.governor_status({"session_id": "sess-orig"}))

    assert rot["ok"] is True
    assert rot["status"] == "active"
    assert rot["compactions"]["count"] == 2
    assert rot["compactions"]["tokens_dropped"] == 60_000 + 75_000
    assert rot["tokens"]["context_window_tokens"] == 128_000
    assert rot["model"] == "claude-opus"
    assert rot["platform"] == "gateway"

    assert orig["status"] == "ended"
    assert orig["last_end_reason"] == "compaction_rotated"
    assert orig["ended_at"] is not None


def test_post_tool_call_explicit_ok_status_ignores_source_error_substrings():
    sid = "sess-read-file"
    tools.on_session_start(session_id=sid)
    big_source = ('{"ok": false}\nError: fake literal\n' + ("x" * 120_000))
    tools.post_tool_call(
        session_id=sid,
        tool_name="read_file",
        status="ok",
        result=big_source,
        duration_ms=15.0,
    )
    st = json.loads(tools.governor_status({"session_id": sid}))
    assert st["tools"]["total_calls"] == 1
    assert st["tools"]["error_calls"] == 0
    assert st["tools"]["consecutive_errors"] == 0


def test_mkdir_under_hermes_home_call_time_importerror_and_deleted_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import types

    home = tmp_path / "partial-hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    # Case 1: partial hermes_constants raising ImportError at call time (missing hermes_dir_acl)
    fake_partial = types.ModuleType("hermes_constants")
    fake_partial.get_hermes_home = lambda: home  # type: ignore[attr-defined]

    def _raise_import_err(path: Path) -> Path:
        del path
        raise ImportError("No module named 'hermes_dir_acl'")

    fake_partial.mkdir_under_hermes_home = _raise_import_err  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hermes_constants", fake_partial)

    tools.on_session_start(session_id="partial-ok")
    st = json.loads(tools.governor_status({"session_id": "partial-ok"}))
    assert st["ok"] is True
    assert (home / "plugin-data" / "autobot-governor" / "governor.db").is_file()

    # Case 2: FileNotFoundError (deleted named profile) must NOT silently recreate directory
    deleted_home = tmp_path / "deleted-profile"
    fake_deleted = types.ModuleType("hermes_constants")
    fake_deleted.get_hermes_home = lambda: deleted_home  # type: ignore[attr-defined]

    def _raise_deleted(path: Path) -> Path:
        raise FileNotFoundError(f"Named profile home does not exist: {path}")

    fake_deleted.mkdir_under_hermes_home = _raise_deleted  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hermes_constants", fake_deleted)

    res = json.loads(tools.governor_status({}))
    assert res["ok"] is False
    assert not deleted_home.exists()


def test_symlink_refusal_on_dirs_and_wal_sidecars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    decoy_dir = tmp_path / "decoy-dir"
    decoy_dir.mkdir()
    decoy_file = tmp_path / "decoy-file"
    decoy_file.write_text("", encoding="utf-8")

    # 1. Symlinked plugin-data root
    h1 = tmp_path / "h1"
    h1.mkdir()
    (h1 / "plugin-data").symlink_to(decoy_dir)
    monkeypatch.setenv("HERMES_HOME", str(h1))
    assert json.loads(tools.governor_status({}))["error"]["code"] == "storage_refused"

    # 2. Symlinked plugin-data/autobot-governor directory
    h2 = tmp_path / "h2"
    (h2 / "plugin-data").mkdir(parents=True)
    (h2 / "plugin-data" / "autobot-governor").symlink_to(decoy_dir)
    monkeypatch.setenv("HERMES_HOME", str(h2))
    assert json.loads(tools.governor_status({}))["error"]["code"] == "storage_refused"

    # 3. Symlinked governor.db-wal and governor.db-shm sidecars
    for suffix in ("-wal", "-shm"):
        h3 = tmp_path / f"h3{suffix}"
        target = h3 / "plugin-data" / "autobot-governor"
        target.mkdir(parents=True)
        (target / f"governor.db{suffix}").symlink_to(decoy_file)
        monkeypatch.setenv("HERMES_HOME", str(h3))
        assert json.loads(tools.governor_status({}))["error"]["code"] == "storage_refused"


def test_retention_pruning_distinct_tool_cap_overflow_and_legacy_migration(
    isolated_hermes_home: Path, monkeypatch: pytest.MonkeyPatch
):
    # 1. Legacy DB migration (table missing context_length column)
    db_dir = isolated_hermes_home / "plugin-data" / "autobot-governor"
    db_dir.mkdir(parents=True, exist_ok=True)
    db_file = db_dir / "governor.db"
    legacy_conn = sqlite3.connect(str(db_file))
    try:
        legacy_conn.executescript(
            """
            CREATE TABLE sessions (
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
            """
        )
        legacy_conn.commit()
    finally:
        legacy_conn.close()

    # Opening via hooks migrates seamlessly and supports huge ints without SQLite OverflowError
    tools.on_session_start(session_id="mig-1")
    tools.post_api_request(
        session_id="mig-1",
        approx_input_tokens=10**30,
        context_length=128_000,
        usage={"input_tokens": 10**30, "output_tokens": 10**30},
    )
    mig_st = json.loads(tools.governor_status({"session_id": "mig-1"}))
    assert mig_st["ok"] is True
    assert mig_st["tokens"]["context_window_tokens"] == 128_000
    assert mig_st["tokens"]["approx_input_tokens"] <= tools.MAX_SQLITE_INT

    # 2. Distinct tool cap per session
    monkeypatch.setattr(tools, "MAX_DISTINCT_TOOLS_PER_SESSION", 5)
    for i in range(9):
        tools.post_tool_call(session_id="mig-1", tool_name=f"dyn_tool_{i}", status="ok")
    conn = sqlite3.connect(str(db_file))
    try:
        raw_counts = conn.execute(
            "SELECT tool_counts_json FROM sessions WHERE session_id = ?", ("mig-1",)
        ).fetchone()[0]
    finally:
        conn.close()
    parsed_counts = json.loads(raw_counts)
    assert len(parsed_counts) <= 5
    assert "_other" in parsed_counts

    # 3. Session retention pruning cap + orphan transition cleanup
    monkeypatch.setattr(tools, "MAX_SESSIONS_RETAINED", 4)
    for i in range(7):
        sid = f"prune-{i}"
        tools.on_session_start(session_id=sid)
        tools.post_api_request(session_id=sid, usage={"prompt_tokens": 140_000, "output_tokens": 50})
        if i < 6:
            tools.on_session_end(session_id=sid, completed=True)

    hist = json.loads(tools.focus_history({"limit": 50}))
    assert hist["session_count"] <= 4
    surviving_ids = {s["session_id"] for s in hist["sessions"]}
    assert "prune-6" in surviving_ids
    assert all(tr["session_id"] in surviving_ids for tr in hist["transitions"])


def test_handoff_brief_redaction_parity_redos_and_bounded_output():
    import time

    sid = "sess-parity"
    tools.on_session_start(session_id=sid)
    tools.post_api_request(session_id=sid, usage={"prompt_tokens": 165_000, "output_tokens": 500})

    # Pure fallback redaction (no ctx bound): Windows, macOS, JWT, Google, AWS STS, DB URL, query params
    win_bs = "C:\\Users\\" + "alice\\workspace\\app"
    win_fs = "C:/Users/" + "bob/workspace/app"
    mac_home = "/Users/" + "carol/dev"
    jwt_tok = "eyJhbGciOiJIUzI1NiJ9." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0." + "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    google_key = "AIza" + "SyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe"
    aws_sts = "AS" + "IAIOSFODNN7EXAMPLE"
    db_url = "postgres://svc:" + "dbPassSecret99@db.internal:5432/prod"
    query_url = "https://api.example/v1/items?api_key=" + "qSecretKey12345&token=qSecretTok98765"
    generic_tok = "token=" + "alphaBetaSecret987654"

    tools.post_tool_call(
        session_id=sid,
        tool_name="fetch\x1b[31m_tool\n",
        status="error",
        error_message=f"{win_bs} {win_fs} {mac_home} {jwt_tok} {db_url} {query_url}",
    )

    res = json.loads(
        tools.handoff_brief(
            {
                "session_id": sid,
                "goal": f"Fix \x1b[32m{google_key}\x1b[0m and {aws_sts} {generic_tok} token=12345",
                "open_items": [f"Clean {win_bs}\nand {mac_home}"],
            }
        )
    )
    assert res["ok"] is True
    assert res["redacted"] is True
    assert res["truncated"] is False
    blob = json.dumps(res)
    for secret in (
        "alice",
        "bob",
        "carol",
        "eyJzdWIiOiIxMjM0NTY3ODkwIn0",
        "SyDaGmWKa4JsXZ",
        "IOSFODNN7EXAMPLE",
        "dbPassSecret99",
        "qSecretKey12345",
        "qSecretTok98765",
        "alphaBetaSecret987654",
        "\x1b[",
    ):
        assert secret not in blob, f"leaked sensitive string: {secret}"
    # Numeric token=12345 is preserved (no false-positive redaction)
    assert "token=12345" in blob

    # Malformed NUL bytes and oversized payloads rejected with bad_argument
    assert json.loads(tools.handoff_brief({"session_id": sid, "goal": "bad\x00goal"}))["error"]["code"] == "bad_argument"
    assert json.loads(tools.handoff_brief({"session_id": sid, "goal": "x" * 10_001}))["error"]["code"] == "bad_argument"
    assert json.loads(tools.handoff_brief({"session_id": sid, "open_items": ["ok\x00bad"]}))["error"]["code"] == "bad_argument"
    assert json.loads(tools.handoff_brief({"session_id": sid, "open_items": ["x"] * 101}))["error"]["code"] == "bad_argument"

    # ReDoS resistance on unclosed PEM headers
    adversarial_pem = ("-----BEGIN RSA PRIVATE KEY-----\n" * 400) + "trailing"
    t0 = time.monotonic()
    _ = tools._redact_text(adversarial_pem)
    assert time.monotonic() - t0 < 0.5

    # Bounded Markdown output cap (<= MAX_HANDOFF_MARKDOWN_CHARS)
    big_items = [f"Open item {i}: " + ("detail " * 50) for i in range(20)]
    capped = json.loads(
        tools.handoff_brief(
            {
                "session_id": sid,
                "goal": "G" * 1000,
                "open_items": big_items,
            }
        )
    )
    assert capped["ok"] is True
    assert capped["truncated"] is True
    assert capped["markdown"].endswith("...[truncated]")
    assert len(capped["markdown"]) <= tools.MAX_HANDOFF_MARKDOWN_CHARS


def test_slash_command_session_key_fallback_and_sanitized_unknown():
    tools.on_session_start(session_id="gw-sess-1")
    tools.post_api_request(session_id="gw-sess-1", usage={"prompt_tokens": 60_000, "output_tokens": 100})

    out = tools.slash_command("status", session_key="gw-sess-1")
    assert "gw-sess-1" in out
    assert "FOCUSED" in out

    # Oversized raw_args rejected cleanly
    assert "exceed" in tools.slash_command("status " + ("a" * 5000))

    # Unknown subcommand strips secrets and control characters
    secret_cmd = "sk-" + "secret1234567890abcdef"
    unk = tools.slash_command(secret_cmd)
    assert secret_cmd not in unk
    assert "Unknown subcommand" in unk
