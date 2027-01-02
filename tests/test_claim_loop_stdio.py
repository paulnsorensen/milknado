"""Two owners run the full claim and acceptance loop through two server processes."""

from __future__ import annotations

import asyncio
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from tests.meta.mcp_contracts import payload
from tests.test_mcp_node import _init_git_repo  # pyright: ignore[reportPrivateUsage]
from tests.test_mcp_stdio_smoke import TIMEOUT_S, server_command, server_env

pytestmark = pytest.mark.real_process

_PR = "https://github.com/example/repo/pull/7"
_ONE, _TWO = "env-1/thread-1", "env-1/thread-2"


@dataclass(frozen=True)
class _Owner:
    """One agent: an identity and its own milknado-mcp process."""

    name: str
    client: Client[StdioTransport]

    async def call(self, tool: str, **arguments: object) -> dict[str, object]:
        return payload(await self.client.call_tool(tool, arguments))

    async def refused(self, tool: str, **arguments: object) -> str:
        result = await self.client.call_tool(tool, arguments, raise_on_error=False)
        assert result.is_error, result
        return str(result.content)

    async def claim(self, node_id: int, key: str, seconds: int = 600) -> dict[str, object]:
        return await self.call("milknado_todo_claim", **self._request(node_id, key, seconds))

    async def claim_refused(self, node_id: int, key: str) -> str:
        return await self.refused("milknado_todo_claim", **self._request(node_id, key, 600))

    def _request(self, node_id: int, key: str, seconds: int) -> dict[str, object]:
        return {
            "node_id": node_id,
            "owner": self.name,
            "request_key": key,
            "lease_seconds": seconds,
        }

    async def review(self, run_id: object, verdict: str, findings: str) -> dict[str, object]:
        return await self.call(
            "milknado_deposit_review",
            run_id=run_id,
            verdict=verdict,
            findings_md=findings,
            reviewer=self.name,
        )

    async def explain(self, node_id: int) -> dict[str, object]:
        node = await self.call("milknado_get_node", node_id=node_id, explain=True)
        return cast(dict[str, object], node["readiness"])

    async def finish(self, claimed: dict[str, object], text: str) -> str:
        """Commit in the claimed checkout, deposit evidence, verify, and close the node."""
        worktree, run_id = Path(str(claimed["worktree_path"])), claimed["run_id"]
        _ = (worktree / "work.txt").write_text(text)
        _ = _git(worktree, "add", "-A")
        _ = _git(worktree, "commit", "-m", text)
        sha = _git(worktree, "rev-parse", "HEAD")
        evidence = [{"kind": "commit", "ref": sha}, {"kind": "pull_request", "ref": _PR}]
        _ = await self.call(
            "milknado_deposit_result", run_id=run_id, payload=text, evidence=evidence
        )
        verdict = await self.call("milknado_node_verify", run_id=run_id)
        assert verdict["ok"] is True, verdict
        _ = await self.call(
            "milknado_todo_set_status", node_id=claimed["node_id"], status="done", run_id=run_id
        )
        return sha


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def _cli(project: Path, *args: str) -> tuple[int, str]:
    command = str(Path(server_command()).with_name("milknado"))
    done = subprocess.run(
        [command, "graph", *args, "--project-root", str(project)],
        env=server_env(project),
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
        check=False,
    )
    return done.returncode, done.stdout + done.stderr


async def _add(owner: _Owner, description: str, **values: object) -> int:
    added = await owner.call("milknado_todo_add", description=description, **values)
    return cast(int, added["id"])


async def _loop(one: _Owner, two: _Owner, project: Path) -> None:
    goal = await _add(one, "goal G", kind="goal")
    first = await _add(one, "task A", parent_id=goal)
    second = await _add(one, "task B", parent_id=goal, prereqs=[first])
    sibling = await _add(one, "task C", parent_id=goal)

    claimed = await one.claim(first, "a-1")
    refusal = await two.claim_refused(second, "b-1")
    assert "task A" in refusal
    assert f"milknado graph explain {first}" in refusal

    other = await two.claim(sibling, "c-1", seconds=1)
    assert other["run_id"] != claimed["run_id"]

    retried = await one.claim(first, "a-1")
    assert (retried["run_id"], retried["worktree_path"]) == (
        claimed["run_id"],
        claimed["worktree_path"],
    )
    runs = cast(list[dict[str, object]], (await one.call("milknado_run_list"))["result"])
    assert [run["node_id"] for run in runs].count(first) == 1

    _ = await one.finish(claimed, "first try")
    await _reject_then_accept(one, two, (first, second))
    await _expire_and_reclaim(one, two, project, other)


async def _reject_then_accept(one: _Owner, two: _Owner, nodes: tuple[int, int]) -> None:
    first, second = nodes
    waiting = await two.explain(second)
    assert waiting["ready"] is False
    assert "done, awaiting acceptance" in json.dumps(waiting["blockers"])
    evidence = cast(list[dict[str, object]], (await two.explain(first))["evidence"])
    attempt = evidence[0]["attempt_id"]

    own = await one.refused(
        "milknado_deposit_review",
        run_id=attempt,
        verdict="approve",
        findings_md="mine",
        reviewer=one.name,
    )
    assert "did the work" in own

    _ = await two.review(attempt, "reject", "the guard is missing")
    reopened = await two.explain(first)
    assert reopened["status"] == "pending"
    assert "the guard is missing" in json.dumps(reopened["review"])
    assert "task A" in await two.claim_refused(second, "b-2")

    redone = await one.claim(first, "a-2")
    assert "the guard is missing" in str(redone["brief"])
    sha = await one.finish(redone, "second try")
    _ = await two.review(redone["run_id"], "approve", "guard added")
    ready = await two.explain(second)
    assert ready["ready"] is True
    assert sha in json.dumps(ready["evidence"])
    assert _PR in json.dumps(ready["evidence"])
    _ = await two.claim(second, "b-3")


async def _expire_and_reclaim(
    one: _Owner, two: _Owner, project: Path, stale: dict[str, object]
) -> None:
    node_id, run_id = cast(int, stale["node_id"]), str(stale["run_id"])
    await asyncio.sleep(1.1)

    assert f"milknado graph reclaim {run_id}" in await one.claim_refused(node_id, "c-2")
    assert (await one.explain(node_id))["status"] == "running"

    code, output = _cli(project, "reclaim", run_id)
    assert code == 0, output
    assert (await one.claim(node_id, "c-3"))["run_id"] != run_id
    assert "no longer owns" in await two.refused(
        "milknado_deposit_result", run_id=run_id, payload="late"
    )


def test_two_owners_complete_the_claim_and_acceptance_loop(tmp_path: Path) -> None:
    _init_git_repo(tmp_path)
    _ = (tmp_path / "milknado.toml").write_text('[milknado]\nquality_gates = ["true"]\n')

    def transport() -> StdioTransport:
        return StdioTransport(
            server_command(), [], env=server_env(tmp_path), cwd=str(tmp_path), keep_alive=False
        )

    async def run() -> None:
        async with (
            Client(transport(), timeout=TIMEOUT_S, init_timeout=TIMEOUT_S) as one,
            Client(transport(), timeout=TIMEOUT_S, init_timeout=TIMEOUT_S) as two,
        ):
            await _loop(_Owner(_ONE, one), _Owner(_TWO, two), tmp_path)

    asyncio.run(asyncio.wait_for(run(), 4 * TIMEOUT_S))
