from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from milknado.domains.common import (
    MilknadoConfig,
    default_config,
)
from milknado.domains.common.agent_argv import (
    WORKER_ALLOWED_TOOLS,
    resolve_execution_agent_command,
    resolve_worker_tools,
    validate_worker_argv,
)
from milknado.domains.common.config import (
    load_config,
    save_config,
)
from milknado.domains.dispatch.runner import (
    run_headless,
)


@pytest.mark.parametrize(
    "executable",
    ["/usr/bin/claude", "./claude", "../claude", "claude-evil", r"claude\evil"],
)
def test_validate_worker_argv_rejects_path_and_prefix_spoofs(executable: str) -> None:
    with pytest.raises(ValueError, match="worker_cmd"):
        validate_worker_argv([executable, "--prompt"])


def test_validate_worker_argv_rejects_symlink_alias(tmp_path: Path) -> None:
    alias = tmp_path / "claude"
    alias.symlink_to("/usr/bin/claude")

    with pytest.raises(ValueError, match="worker_cmd"):
        validate_worker_argv([str(alias)])


def test_validate_worker_argv_accepts_only_exact_bare_executables() -> None:
    for executable in (
        "claude",
        "codex",
        "copilot",
        "crush",
        "cursor-agent",
        "gemini",
        "omp",
        "opencode",
    ):
        argv = [executable, "--prompt"]
        assert validate_worker_argv(argv) is None
        assert argv == [executable, "--prompt"]


def test_worker_allowlist_grants_track_follow_up_not_delete_or_edit() -> None:
    claude = WORKER_ALLOWED_TOOLS["claude"]
    assert "mcp__milknado__milknado_track_follow_up" in claude
    joined = ",".join(claude)
    assert "delete_node" not in joined
    assert "edit_node" not in joined


def test_dispatch_rejects_path_spoof_before_process_spawn(tmp_path: Path) -> None:
    process = MagicMock()
    with pytest.raises(ValueError, match="worker_cmd"):
        _ = run_headless(
            tmp_path,
            node_id=1,
            brief="brief",
            worker_cmd="/tmp/claude",
            default_cmd="omp",
            process=process,
        )
    process.assert_not_called()


def test_worker_allowlist_cannot_invoke_rtk_run() -> None:
    for tools in WORKER_ALLOWED_TOOLS.values():
        assert all("rtk" not in tool.lower() for tool in tools)


def test_gemini_worker_allowlist_grants_track_follow_up() -> None:
    assert "milknado_track_follow_up" in WORKER_ALLOWED_TOOLS["gemini"]


def test_worker_allowlist_grants_serena_symbol_tools() -> None:
    claude = WORKER_ALLOWED_TOOLS["claude"]
    assert "mcp__serena__replace_symbol_body" in claude
    assert "mcp__serena__find_symbol" in claude
    # Shell-exec stays out: no granted serena tool may execute a shell/command.
    serena_shell = [
        t for t in claude if t.startswith("mcp__serena__") and ("shell" in t or "execute" in t)
    ]
    assert not serena_shell
    gemini = WORKER_ALLOWED_TOOLS["gemini"]
    assert "replace_symbol_body" in gemini
    assert "find_symbol" in gemini
    # Same Serena-scoped check for Gemini's raw (unprefixed) names: derive the
    # granted serena tool set from the Claude entries and assert none can exec.
    # Scoping to serena tools — rather than scanning the whole allowlist —
    # keeps the intentionally-granted ShellTool(rtk *) out of the check.
    serena_names = {
        t.removeprefix("mcp__serena__") for t in claude if t.startswith("mcp__serena__")
    }
    gemini_serena = [t for t in gemini if t in serena_names]
    assert not [t for t in gemini_serena if "shell" in t or "execute" in t]


def test_resolve_execution_uses_override() -> None:
    assert (
        resolve_execution_agent_command(
            "claude",
            execution_agent="my-exec --flag",
        )
        == "my-exec --flag"
    )


def test_load_config_roundtrip_execution_agent(tmp_path: Path) -> None:
    cfg_path = tmp_path / "milknado.toml"
    cfg = MilknadoConfig(
        agent_family="gemini",
        execution_agent="gemini --model gemini-2.5-flash -p --yolo",
        project_root=tmp_path,
        db_path=tmp_path / ".milknado" / "milknado.db",
    )
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.agent_family == "gemini"
    assert "gemini" in loaded.execution_agent


def test_load_config_accepts_omp_with_explicit_execution_agent(tmp_path: Path) -> None:
    cfg_path = tmp_path / "milknado.toml"
    _ = cfg_path.write_text(
        '[milknado]\nagent_family = "omp"\nexecution_agent = "omp -p --tools=read"\n',
        encoding="utf-8",
    )

    loaded = load_config(cfg_path, include_global=False)

    assert loaded.execution_agent == "omp -p --tools=read"


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ('[milknado]\nagent_family = "omp"\n', "requires an explicit execution_agent"),
        (
            '[milknado]\nagent_family = "omp"\nexecution_agent = "omp -p"\n'  # pyright: ignore[reportImplicitStringConcatenation]
            "[milknado.worker.tools]\nomp = []\n",
            "worker.tools.omp",
        ),
        (
            '[milknado]\nagent_family = "omp"\nexecution_agent = "omp -p"\n'  # pyright: ignore[reportImplicitStringConcatenation]
            "[milknado.flavor.implement]\ntools = []\n",
            "flavor.*].tools",
        ),
    ],
)
def test_load_config_rejects_omp_implicit_or_translated_tools(
    tmp_path: Path, config: str, message: str
) -> None:
    cfg_path = tmp_path / "milknado.toml"
    _ = cfg_path.write_text(config, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        _ = load_config(cfg_path, include_global=False)


def test_default_config_uses_claude_preset(tmp_path: Path) -> None:
    cfg = default_config(tmp_path)
    assert cfg.agent_family == "claude"
    assert "--model sonnet" in cfg.execution_agent


def test_load_config_rejects_unknown_family(tmp_path: Path) -> None:
    cfg_path = tmp_path / "milknado.toml"
    _ = cfg_path.write_text(
        '[milknado]\nagent_family = "unknown"\n',
        encoding="utf-8",
    )
    try:
        _ = load_config(cfg_path)
        pytest.fail("Expected ValueError for invalid agent_family")
    except ValueError as exc:
        assert "Invalid agent_family" in str(exc)


# ── resolve_worker_tools / structured allowlist ───────────────────────────────


def test_resolve_worker_tools_default_returns_family_baseline() -> None:
    tools = resolve_worker_tools("claude", None)
    assert tools == WORKER_ALLOWED_TOOLS["claude"]


def test_resolve_worker_tools_explicit_list_replaces_default() -> None:
    tools = resolve_worker_tools("claude", ["Read", "Edit"])
    assert tools == ("Read", "Edit")
    # And the family default really is dropped.
    assert "mcp__serena__find_symbol" not in tools


def test_resolve_worker_tools_sentinel_expands_family_default() -> None:
    tools = resolve_worker_tools(
        "claude",
        ["...", "mcp__github__*", "Read"],  # Read already in default
    )
    assert tools[: len(WORKER_ALLOWED_TOOLS["claude"])] == WORKER_ALLOWED_TOOLS["claude"]
    assert "mcp__github__*" in tools
    assert tools.count("Read") == 1


def test_resolve_worker_tools_list_without_sentinel_replaces() -> None:
    tools = resolve_worker_tools("claude", ["Read", "Write"])
    assert "Write" in tools
    assert "mcp__serena__find_symbol" not in tools  # default dropped


def test_resolve_worker_tools_sentinel_at_end() -> None:
    tools = resolve_worker_tools(
        "claude",
        ["Read", "Write", "Edit", "..."],
    )
    # Read/Write/Edit come first (first-wins dedup), then expanded defaults without dups.
    assert tools[:3] == ("Read", "Write", "Edit")
    assert "mcp__serena__find_symbol" in tools


def test_resolve_worker_tools_rejects_multiple_sentinels() -> None:
    with pytest.raises(ValueError, match='at most one "..." sentinel'):
        _ = resolve_worker_tools("claude", ["...", "Read", "..."])


def test_resolve_execution_agent_uses_tools_kwarg() -> None:
    cmd = resolve_execution_agent_command("claude", tools=["Read", "Edit"])
    assert "--allowedTools 'Read,Edit'" in cmd


def test_resolve_execution_agent_override_wins_over_tools() -> None:
    # Explicit execution_agent string opts out of the allowlist machinery.
    cmd = resolve_execution_agent_command(
        "claude",
        execution_agent="my-exec --custom",
        tools=["Read"],
    )
    assert cmd == "my-exec --custom"


def test_resolve_execution_agent_unknown_family_raises() -> None:
    # No default command template exists for an unrecognised family; building
    # one must fail loudly rather than silently emit a broken CLI string.
    try:
        _ = resolve_execution_agent_command("powershell", tools=["Read"])
        pytest.fail("Expected KeyError for unknown execution family")
    except KeyError as exc:
        assert "powershell" in str(exc)


def test_resolve_execution_agent_gemini_builds_allowed_tools() -> None:
    cmd = resolve_execution_agent_command("gemini", tools=["find_symbol"])
    assert cmd.startswith("gemini")
    assert "--allowed-tools 'find_symbol'" in cmd


def test_resolve_execution_agent_cursor_ignores_tools() -> None:
    # cursor-agent has no headless tool allowlist; the command is fixed.
    cmd = resolve_execution_agent_command("cursor", tools=["Read"])
    assert cmd == "cursor-agent --model sonnet -p"


def test_resolve_execution_agent_codex_ignores_tools() -> None:
    # codex scopes via --sandbox, not a tool allowlist; the command is fixed.
    cmd = resolve_execution_agent_command("codex", tools=["Read"])
    assert cmd.startswith("codex exec")
    assert "--sandbox workspace-write" in cmd


def test_load_config_structured_worker_tools_single_list(tmp_path: Path) -> None:
    cfg_path = tmp_path / "milknado.toml"
    _ = cfg_path.write_text(
        (
            "[milknado]\n"
            'agent_family = "claude"\n\n'
            "[milknado.worker.tools]\n"
            'claude = ["...", "mcp__github__*"]\n'
        ),
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert "mcp__github__*" in cfg.execution_agent


def test_load_config_structured_worker_tools_replace(tmp_path: Path) -> None:
    cfg_path = tmp_path / "milknado.toml"
    _ = cfg_path.write_text(
        (
            "[milknado]\n"
            'agent_family = "claude"\n\n'
            "[milknado.worker.tools]\n"
            'claude = ["Read", "Edit"]\n'
        ),
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert "Read,Edit" in cfg.execution_agent
    # Default tool dropped because single-list without sentinel replaces.
    assert "mcp__serena__find_symbol" not in cfg.execution_agent


def test_load_config_structured_worker_tools_rejects_non_string_item(tmp_path: Path) -> None:
    cfg_path = tmp_path / "milknado.toml"
    _ = cfg_path.write_text(
        ('[milknado]\nagent_family = "claude"\n\n[milknado.worker.tools]\nclaude = [42]\n'),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be a non-empty string"):
        _ = load_config(cfg_path)


def test_load_config_explicit_execution_agent_bypasses_worker_tools(tmp_path: Path) -> None:
    cfg_path = tmp_path / "milknado.toml"
    _ = cfg_path.write_text(
        (
            "[milknado]\n"
            'agent_family = "claude"\n'
            'execution_agent = "claude --custom"\n\n'
            "[milknado.worker.tools]\n"
            'claude = ["...", "mcp__github__*"]\n'
        ),
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert cfg.execution_agent == "claude --custom"
