"""Agent CLI argv helpers for execution workers."""

from __future__ import annotations

import json
import shlex
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

AGENT_FAMILIES: Final[frozenset[str]] = frozenset({"claude", "codex", "cursor", "gemini", "omp"})

# Per-family tool allowlists for deny-by-default execution workers. Families
# without CLI-level tool restriction receive no host-shell capability here.
WORKER_ALLOWED_TOOLS: Final[dict[str, tuple[str, ...]]] = {
    "claude": (
        # serena shell execution is intentionally omitted.
        "mcp__serena__get_symbols_overview",
        "mcp__serena__find_symbol",
        "mcp__serena__find_referencing_symbols",
        "mcp__serena__find_declaration",
        "mcp__serena__find_implementations",
        "mcp__serena__get_diagnostics_for_file",
        "mcp__serena__replace_symbol_body",
        "mcp__serena__insert_before_symbol",
        "mcp__serena__insert_after_symbol",
        "mcp__serena__replace_content",
        "mcp__serena__rename_symbol",
        "mcp__serena__safe_delete_symbol",
        "mcp__milknado__milknado_track_follow_up",
        "mcp__milknado__milknado_deposit_result",
        "mcp__milknado__milknado_deposit_review",
        "Read",
        "Edit",
        "Write",
        "Glob",
        "Grep",
        "MultiEdit",
    ),
    # Gemini uses raw MCP tool names (no mcp__server__ prefix) + ShellTool(pattern) for shell.
    "gemini": (
        # serena symbol layer (raw names; shell-exec intentionally omitted).
        "get_symbols_overview",
        "find_symbol",
        "find_referencing_symbols",
        "find_declaration",
        "find_implementations",
        "get_diagnostics_for_file",
        "replace_symbol_body",
        "insert_before_symbol",
        "insert_after_symbol",
        "replace_content",
        "rename_symbol",
        "safe_delete_symbol",
        "milknado_track_follow_up",
        "milknado_deposit_result",
        "milknado_deposit_review",
        "read_file",
        "write_file",
        "edit_file",
    ),
}

# Worker subprocesses may only invoke a known AI-agent CLI. Matching the exact
# bare token rejects both prefix tricks (`claude-evil`) and absolute/relative
# paths (`/usr/bin/claude`, `./claude`).
ALLOWED_WORKER_EXECUTABLES: frozenset[str] = frozenset(
    {"claude", "codex", "copilot", "crush", "cursor-agent", "gemini", "omp", "opencode"}
)


def validate_worker_argv(argv: Sequence[str]) -> None:
    """Reject worker argv unless its executable is an allowed bare token.

    Path-bearing tokens are rejected instead of being normalized to a basename:
    the exact token that passes validation is the token the subprocess executes.
    """
    executable = argv[0] if argv else ""
    if (
        not executable
        or executable not in ALLOWED_WORKER_EXECUTABLES
        or "/" in executable
        or "\\" in executable
    ):
        shown = Path(executable).name if executable else ""
        raise ValueError(
            "worker_cmd must start with one of "
            + f"{sorted(ALLOWED_WORKER_EXECUTABLES)!r}; got {shown!r}"
        )


# Agents in this set receive the node brief as a trailing positional argument
# rather than on stdin. Kept alongside ALLOWED_WORKER_EXECUTABLES so the brief-
# delivery trait lives with the executable identities it keys off, not as a
# magic string in the dispatch runner.
POSITIONAL_BRIEF_EXECUTABLES: frozenset[str] = frozenset({"omp"})


def resolve_worker_tools(
    family: str,
    tools: Sequence[str] | None,
) -> tuple[str, ...]:
    """Resolve a single-list tool spec with an optional ``...`` sentinel."""
    if tools is None:
        return WORKER_ALLOWED_TOOLS.get(family, ())
    validate_worker_tool_sentinels(tools)
    base = WORKER_ALLOWED_TOOLS.get(family, ())
    expanded: list[str] = []
    for item in tools:
        if item == "...":
            expanded.extend(base)
        else:
            expanded.append(item)
    seen: set[str] = set()
    result: list[str] = []
    for t in expanded:
        if t not in seen:
            seen.add(t)
            result.append(t)
    return tuple(result)


def validate_worker_tool_sentinels(tools: Sequence[str]) -> None:
    if tools.count("...") > 1:
        raise ValueError('worker tools may contain at most one "..." sentinel')


def _default_execution_command(family: str, tools: Sequence[str]) -> str:
    """Build the family-specific default execution command from a tool list."""
    csv = ",".join(tools)
    if family == "claude":
        return f"claude --model sonnet -p --allowedTools '{csv}'"
    if family == "gemini":
        # --allowed-tools replaces --yolo; workers remain deny-by-default.
        return f"gemini --model gemini-2.5-flash -p --allowed-tools '{csv}'"
    if family == "cursor":
        return "cursor-agent --model sonnet -p"
    if family == "codex":
        return "codex exec --model gpt-5.4-mini --sandbox workspace-write"
    raise KeyError(family)


def resolve_execution_agent_command(
    family: str,
    *,
    execution_agent: str | None = None,
    tools: Sequence[str] | None = None,
) -> str:
    """Return the execution agent command for loop workers.

    Explicit commands remain configurable, but every consuming subprocess
    boundary validates their executable with :func:`validate_worker_argv`.
    """
    override = (execution_agent or "").strip()
    if override:
        return override
    effective_tools = tuple(tools) if tools is not None else WORKER_ALLOWED_TOOLS.get(family, ())
    return _default_execution_command(family, effective_tools)


@dataclass(frozen=True)
class NodeAgentSession:
    """Node-scoped agent session retained across review/redispatch rounds."""

    node_id: int
    family: str
    session_id: str
    worktree_path: str
    created_at: str


def capture_session_id(family: str, first_turn_json: str) -> str:
    """Extract a resumable session id from one adapter's first-turn JSON."""
    try:
        payload = cast(object, json.loads(first_turn_json))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{family}: could not parse first-turn JSON output for session id"
        ) from exc
    candidates: list[object] = []
    keys = ("session_id", "sessionId") if family == "omp" else ("session_id",)
    if isinstance(payload, dict):
        candidates.extend(cast(dict[str, object], payload).get(key) for key in keys)
        if family == "codex":
            candidates.extend(
                cast(dict[str, object], nested).get("session_id")
                for key in ("msg", "event", "data")
                if isinstance((nested := cast(dict[str, object], payload).get(key)), dict)
            )
    elif isinstance(payload, list):
        for item in cast(list[object], payload):
            if isinstance(item, dict):
                candidates.extend(cast(dict[str, object], item).get(key) for key in keys)
    session_id = next(
        (value for value in candidates if isinstance(value, str) and value.strip()), None
    )
    if session_id is None:
        raise ValueError(f"{family}: first-turn JSON output carried no session_id; cannot resume")
    return session_id.strip()


def build_resume_command(command: str, family: str, session_id: str) -> str:
    """Add a session resume selector without dropping model/effort flags."""
    argv = shlex.split(command)
    if not argv:
        raise ValueError("agent command must not be empty")
    if family in {"claude", "gemini", "omp"}:
        argv.extend(["--resume", session_id])
    elif family == "codex":
        try:
            exec_index = argv.index("exec")
        except ValueError:
            exec_index = len(argv) - 1
        argv[exec_index + 1 : exec_index + 1] = ["resume", session_id]
    else:
        raise ValueError(f"unsupported resume family: {family!r}")
    return shlex.join(argv)
