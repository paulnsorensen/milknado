"""The agent brief stays short and names only tools and commands that exist."""

from __future__ import annotations

import re
from typing import cast

import tiktoken
from typer.testing import CliRunner

from milknado.cli import app
from milknado.domains.batching.weights import (
    _get_encoder,  # pyright: ignore[reportPrivateUsage]
)
from tests.meta.mcp_contracts import registered_tools

_MAX_TOKENS = 2000


def _brief() -> str:
    printed = CliRunner().invoke(app, ["graph", "brief"])
    assert printed.exit_code == 0, printed.output
    return printed.output


def test_brief_fits_its_token_budget() -> None:
    encoder: tiktoken.Encoding = _get_encoder()
    assert 300 < len(encoder.encode(_brief())) <= _MAX_TOKENS


def test_brief_covers_each_step_of_the_loop() -> None:
    brief = _brief()
    for step in ("Find work", "blocked", "Claim", "Renew", "evidence", "acceptance"):
        assert step in brief


def test_brief_names_only_real_tools_arguments_and_commands() -> None:
    brief, tools = _brief(), registered_tools()
    found = re.findall(r"`(milknado_\w+)\((.*?)\)`", brief, re.DOTALL)
    calls = cast(list[tuple[str, str]], found)
    assert len(calls) >= 7
    for name, arguments in calls:
        known = cast(dict[str, object], tools[name].inputSchema["properties"])
        named = cast(list[str], re.findall(r"(\w+)=", arguments))
        assert set(named) <= set(known), name

    commands = cast(list[str], re.findall(r"`milknado graph (\w+)", brief))
    assert set(commands) == {"explain", "reclaim", "accept"}
    for command in commands:
        assert CliRunner().invoke(app, ["graph", command, "--help"]).exit_code == 0
