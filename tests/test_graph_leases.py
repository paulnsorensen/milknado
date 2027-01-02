"""A leased claim: one owner, one request key, and a time limit that only a reclaim ends."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import pytest
from typer.testing import CliRunner

from milknado.cli import app
from milknado.domains.common import NodeKind, NodeSpec, NodeStatus, RunResult
from milknado.domains.common.claims import LeaseRequest, NodeClaim
from milknado.domains.common.errors import PrerequisitesIncomplete
from milknado.domains.common.readiness import AttemptReview
from milknado.domains.dispatch import now_iso
from milknado.domains.graph import MikadoGraph
from milknado.mcp._core import open_graph
from milknado.mcp.node import milknado_todo_claim
from milknado.mcp.todo_mutate import milknado_set_subtree_status, milknado_todo_set_status
from tests.test_mcp_node import _init_git_repo  # pyright: ignore[reportPrivateUsage]

_START = datetime(2026, 1, 2, 12, 0, tzinfo=UTC)
_LATE = _START + timedelta(hours=2)
_ONE = LeaseRequest("env-1/thread-1", "key-1", 60)
_TWO = LeaseRequest("env-1/thread-2", "key-1", 60)


def _siblings(graph: MikadoGraph) -> tuple[int, int, int]:
    goal = graph.add_node("goal G", spec=NodeSpec(kind=NodeKind.GOAL)).id
    return goal, graph.add_node("task A", goal).id, graph.add_node("task C", goal).id


def _claim(graph: MikadoGraph, node_id: int, run_id: str, lease: LeaseRequest = _ONE) -> NodeClaim:
    claim = graph.claim_leased(node_id, run_id, lease, now=_START)
    graph.runs.start(run_id, node_id, "", now_iso(), None)
    return claim


def _status(graph: MikadoGraph, node_id: int) -> NodeStatus:
    node = graph.get_node(node_id)
    assert node is not None
    return node.status


def test_two_owners_hold_sibling_nodes_under_one_goal(graph: MikadoGraph) -> None:
    _, first, other = _siblings(graph)

    one = _claim(graph, first, "run-a")
    two = _claim(graph, other, "run-c", _TWO)

    assert (one.owner, two.owner) == ("env-1/thread-1", "env-1/thread-2")
    with pytest.raises(ValueError, match="held by 'env-1/thread-1' as attempt run-a until"):
        _ = graph.claim_leased(
            first, "run-x", LeaseRequest("env-1/thread-2", "key-2", 60), now=_START
        )


def test_retry_with_the_same_key_returns_the_same_attempt_and_renews(graph: MikadoGraph) -> None:
    _, first, other = _siblings(graph)
    held = _claim(graph, first, "run-a")
    later = _START + timedelta(seconds=30)

    retried = graph.claim_leased(first, "run-x", _ONE, now=later)

    assert retried.run_id == "run-a"
    assert retried.expires_at == (later + timedelta(seconds=60)).isoformat()
    assert retried.expires_at > held.expires_at
    assert graph.runs.get("run-x") is None
    with pytest.raises(ValueError, match=f"already claimed node {first}"):
        _ = graph.claim_leased(other, "run-y", _ONE)


def test_retry_before_setup_ends_does_not_start_a_second_setup(graph: MikadoGraph) -> None:
    _, first, _ = _siblings(graph)
    _ = graph.claim_leased(first, "run-a", _ONE, now=_START)

    with pytest.raises(ValueError, match="run-a is still being set up"):
        _ = graph.claim_leased(first, "run-x", _ONE, now=_START)


def test_key_of_an_ended_attempt_needs_a_new_key(graph: MikadoGraph) -> None:
    _, first, _ = _siblings(graph)
    _ = _claim(graph, first, "run-a")
    assert graph.release(first, "run-a")

    with pytest.raises(ValueError, match="run-a no longer holds node .* new request_key"):
        _ = graph.claim_leased(first, "run-x", _ONE)


def test_finished_attempt_answers_a_retry_without_a_new_lease(graph: MikadoGraph) -> None:
    _, first, _ = _siblings(graph)
    held = _claim(graph, first, "run-a")
    assert graph.mark_terminal(first, "run-a", NodeStatus.DONE)

    assert graph.claim_leased(first, "run-x", _ONE, now=_LATE) == held


def test_expired_lease_stays_until_a_reclaim_names_it(graph: MikadoGraph) -> None:
    _, first, _ = _siblings(graph)
    _ = _claim(graph, first, "run-a")

    with pytest.raises(ValueError, match="run-a is held by 'env-1/thread-1' until"):
        _ = graph.reclaim_expired("run-a", now=_START)
    with pytest.raises(ValueError, match="expired.*milknado graph reclaim run-a"):
        _ = graph.claim_leased(first, "run-b", _TWO, now=_LATE)
    assert not graph.try_reclaim(first, now=now_iso())
    assert _status(graph, first) is NodeStatus.RUNNING

    assert graph.reclaim_expired("run-a", now=_LATE).run_id == "run-a"

    run = graph.runs.get("run-a")
    assert run is not None
    assert (run["status"], run["error"]) == ("failed", "lease expired and was reclaimed")
    assert graph.claim_leased(first, "run-b", _TWO, now=_LATE).run_id == "run-b"
    with pytest.raises(ValueError, match="no longer holds"):
        _ = graph.reclaim_expired("run-a", now=_LATE)
    with pytest.raises(ValueError, match="no leased claim"):
        _ = graph.reclaim_expired("run-z", now=_LATE)


def test_only_the_holder_changes_a_leased_node(graph: MikadoGraph) -> None:
    goal, first, _ = _siblings(graph)
    _ = _claim(graph, first, "run-a")

    for target in (NodeStatus.DONE, NodeStatus.PENDING, NodeStatus.BLOCKED):
        with pytest.raises(ValueError, match="held by 'env-1/thread-1'"):
            _ = graph.set_todo_status(first, target)
    with pytest.raises(ValueError, match="held by 'env-1/thread-1'"):
        _ = graph.set_subtree_status(goal, NodeStatus.DONE)
    with pytest.raises(ValueError, match="run-b no longer holds"):
        _ = graph.set_todo_status(first, NodeStatus.DONE, "run-b")

    assert graph.set_todo_status(first, NodeStatus.DONE, "run-a")


def test_owner_cannot_accept_its_own_attempt(graph: MikadoGraph) -> None:
    _, first, other = _siblings(graph)
    _ = _claim(graph, first, "run-a")
    _ = _claim(graph, other, "run-c", LeaseRequest(_ONE.owner, "key-2", 60))
    assert graph.mark_terminal(first, "run-a", NodeStatus.DONE)

    for reviewer in (_ONE.owner, "run-c"):
        with pytest.raises(ValueError, match="did the work"):
            graph.decide_attempt(first, AttemptReview("run-a", reviewer, "approve", "ok"))
    graph.decide_attempt(first, AttemptReview("run-a", _TWO.owner, "approve", "ok"))


def test_lease_respects_prerequisites_and_a_foreign_goal_claim(graph: MikadoGraph) -> None:
    goal, first, other = _siblings(graph)
    _ = graph.add_edge(other, first)
    with pytest.raises(PrerequisitesIncomplete, match="task A"):
        _ = graph.claim_leased(other, "run-c", _ONE)

    assert graph.claim_or_reclaim_goal(goal, _ONE.owner, now=now_iso())
    with pytest.raises(ValueError, match="goal is claimed by 'env-1/thread-1'"):
        _ = graph.claim_leased(first, "run-a", _TWO)
    assert graph.claim_leased(first, "run-a", _ONE).run_id == "run-a"


def test_explain_names_the_holder_and_the_reclaim_command(graph: MikadoGraph) -> None:
    _, first, _ = _siblings(graph)
    _ = _claim(graph, first, "run-a")

    (report,) = graph.explain_readiness(first)

    assert "held by 'env-1/thread-1' as attempt run-a" in report.reason
    assert "expired" in report.reason  # _START is in the past
    assert report.next_command == "milknado graph reclaim run-a"


@pytest.mark.parametrize(
    ("owner", "key", "seconds"),
    [("", "k", 60), ("o", " ", 60), ("o", "k", 0), ("o", "k", 90_000)],
)
def test_lease_request_is_validated(owner: str, key: str, seconds: int) -> None:
    with pytest.raises(ValueError, match="owner and request_key|lease_seconds"):
        _ = LeaseRequest(owner, key, seconds)


def _call(tool: object, **kwargs: object) -> dict[str, object]:
    return cast(Callable[..., dict[str, object]], getattr(tool, "fn", tool))(**kwargs)


def _mcp_goal(root: Path) -> tuple[int, int, int]:
    _init_git_repo(root)
    _ = (root / "milknado.toml").write_text('[milknado]\nquality_gates = ["true"]\n')
    graph, _cfg = open_graph(root)
    try:
        return _siblings(graph)
    finally:
        graph.close()


def test_mcp_claim_retry_returns_the_first_worktree(tmp_path: Path) -> None:
    _, first, _ = _mcp_goal(tmp_path)
    args = {
        "node_id": first,
        "project_root": str(tmp_path),
        "owner": "thread-1",
        "request_key": "key-1",
    }

    with pytest.raises(ValueError, match="owner and request_key"):
        _ = _call(milknado_todo_claim, **{**args, "request_key": ""})
    claimed = _call(milknado_todo_claim, **args)
    retried = _call(milknado_todo_claim, **args)

    assert retried["run_id"] == claimed["run_id"]
    assert retried["worktree_path"] == claimed["worktree_path"] is not None
    assert str(retried["lease_expires_at"]) >= str(claimed["lease_expires_at"])
    graph, _cfg = open_graph(tmp_path)
    assert len(graph.runs.for_node(first)) == 1
    graph.close()


def test_mcp_status_change_needs_the_attempt_id(tmp_path: Path) -> None:
    goal, first, _ = _mcp_goal(tmp_path)
    root = str(tmp_path)
    claimed = _call(
        milknado_todo_claim, node_id=first, project_root=root, owner="t1", request_key="k"
    )

    with pytest.raises(ValueError, match="held by 't1'"):
        _ = _call(milknado_todo_set_status, node_id=first, status="pending", project_root=root)
    with pytest.raises(ValueError, match="held by 't1'"):
        _ = _call(milknado_set_subtree_status, root_id=goal, status="done", project_root=root)
    released = _call(
        milknado_todo_set_status,
        node_id=first,
        status="pending",
        project_root=root,
        run_id=claimed["run_id"],
    )
    assert released["status"] == "pending"


def test_cli_reclaim_releases_only_an_expired_lease(tmp_path: Path) -> None:
    _, first, other = _mcp_goal(tmp_path)
    graph, _cfg = open_graph(tmp_path)
    _ = _claim(graph, first, "run-a")
    _ = graph.claim_leased(other, "run-c", _TWO)
    graph.close()

    def reclaim(run_id: str) -> tuple[int, str]:
        args = ["graph", "reclaim", run_id, "--project-root", str(tmp_path)]
        result = CliRunner().invoke(app, args)
        return result.exit_code, result.output

    code, output = reclaim("run-c")
    assert code == 1
    assert "held by" in output
    code, output = reclaim("run-a")
    assert code == 0
    assert f"node {first}" in output


def test_runner_claims_keep_their_process_liveness_check(graph: MikadoGraph) -> None:
    _, first, _ = _siblings(graph)
    dead = 2**31 - 1
    assert graph.claim_node(first, "run-a", now=now_iso(), pid=dead)
    graph.runs.start("run-a", first, "", now_iso(), None)
    graph.runs.finish("run-a", RunResult("failed", 1, False, now_iso()))

    assert graph.try_reclaim(first, now=now_iso())
    assert _status(graph, first) is NodeStatus.PENDING
