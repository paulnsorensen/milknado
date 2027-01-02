"""A prerequisite satisfies its dependents only when its result is accepted."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from milknado.cli import app
from milknado.domains.common import NodeKind, NodeSpec, NodeStatus
from milknado.domains.common.errors import PrerequisitesIncomplete
from milknado.domains.common.readiness import AttemptReview
from milknado.domains.dispatch import now_iso, render_brief
from milknado.domains.graph import MikadoGraph
from milknado.mcp.run import milknado_deposit_review
from milknado.project import open_project


def _approve(attempt: str | None = "run-a", reviewer: str = "reviewer") -> AttemptReview:
    return AttemptReview(attempt, reviewer, "approve", "looks right")


def _reject(attempt: str | None = "run-a") -> AttemptReview:
    return AttemptReview(attempt, "reviewer", "reject", "the guard is missing")


def _finish(graph: MikadoGraph, node_id: int, run_id: str) -> None:
    assert graph.claim_node(node_id, run_id, now=now_iso())
    graph.runs.start(run_id, node_id, "", now_iso(), None)
    assert graph.mark_terminal(node_id, run_id, NodeStatus.DONE)


def _finished_chain(graph: MikadoGraph) -> tuple[int, int, int]:
    goal = graph.add_node("goal G", spec=NodeSpec(kind=NodeKind.GOAL)).id
    first = graph.add_node("task A", goal).id
    second = graph.add_node("task B", goal, NodeSpec(prereqs=(first,))).id
    _finish(graph, first, "run-a")
    return goal, first, second


def _status(graph: MikadoGraph, node_id: int) -> NodeStatus:
    node = graph.get_node(node_id)
    assert node is not None
    return node.status


def test_done_prerequisite_blocks_until_it_is_accepted(graph: MikadoGraph) -> None:
    _, first, second = _finished_chain(graph)

    assert [node.id for node in graph.get_ready_nodes()] == []
    with pytest.raises(PrerequisitesIncomplete, match="awaiting acceptance") as error:
        _ = graph.claim_node(second, "run-b", now=now_iso())
    command = error.value.blockers[0].next_command
    assert 'milknado_deposit_review(run_id="run-a"' in command
    assert f"milknado graph accept {first}" in command

    graph.decide_attempt(first, _approve())

    assert [node.id for node in graph.get_ready_nodes()] == [second]
    assert graph.claim_node(second, "run-b", now=now_iso())


def test_goal_closes_only_over_accepted_children(graph: MikadoGraph) -> None:
    goal = graph.add_node("goal", spec=NodeSpec(kind=NodeKind.GOAL)).id
    child = graph.add_node("child", goal).id
    _finish(graph, child, "run-a")

    with pytest.raises(PrerequisitesIncomplete):
        _ = graph.set_todo_status(goal, NodeStatus.DONE)
    assert graph.complete_root() is False
    assert graph.reconcile_completed_goals() == 0

    graph.decide_attempt(child, _approve())
    assert graph.reconcile_completed_goals() == 1


def test_rejection_reopens_the_same_node_with_its_findings(graph: MikadoGraph) -> None:
    _, first, second = _finished_chain(graph)

    graph.decide_attempt(first, _reject())

    assert _status(graph, first) is NodeStatus.PENDING
    (reopened,) = graph.explain_readiness(first)
    assert reopened.ready
    assert reopened.review == _reject()
    assert "the guard is missing" in render_brief(graph, first)
    with pytest.raises(PrerequisitesIncomplete):
        _ = graph.claim_node(second, "run-b", now=now_iso())

    _finish(graph, first, "run-a2")
    assert graph.explain_readiness(second)[0].blockers[0].state == "done, awaiting acceptance"
    graph.decide_attempt(first, _approve("run-a2"))
    assert graph.explain_readiness(second)[0].ready


def test_decision_judges_only_the_finished_attempt(graph: MikadoGraph) -> None:
    _, first, second = _finished_chain(graph)
    graph.decide_attempt(first, _reject())

    with pytest.raises(ValueError, match="run-a is not the finished attempt"):
        graph.decide_attempt(first, _approve())
    with pytest.raises(ValueError, match="is not the finished attempt"):
        graph.decide_attempt(second, _approve("run-b"))


def test_repeated_decision_is_idempotent_and_acceptance_is_final(graph: MikadoGraph) -> None:
    _, first, _ = _finished_chain(graph)
    graph.decide_attempt(first, _approve())
    graph.decide_attempt(first, _approve())

    assert len(graph.runs.reviews_for_node(first)) == 1
    with pytest.raises(ValueError, match="already accepted by reviewer"):
        graph.decide_attempt(first, _reject())
    assert _status(graph, first) is NodeStatus.DONE


def test_repeated_rejection_is_idempotent(graph: MikadoGraph) -> None:
    _, first, _ = _finished_chain(graph)
    graph.decide_attempt(first, _reject())
    graph.decide_attempt(first, _reject())

    assert len(graph.runs.reviews_for_node(first)) == 1


@pytest.mark.parametrize("reviewer", ["run-a", "run-a-inner", " "])
def test_worker_cannot_judge_its_own_attempt(graph: MikadoGraph, reviewer: str) -> None:
    _, first, _ = _finished_chain(graph)
    graph.runs.start("run-a-inner", first, "", now_iso(), None)

    with pytest.raises(ValueError, match="reviewer"):
        graph.decide_attempt(first, _approve(reviewer=reviewer))

    assert not graph.runs.reviews_for_node(first)


def test_claiming_process_cannot_judge_its_own_attempt(graph: MikadoGraph) -> None:
    goal = graph.add_node("goal", spec=NodeSpec(kind=NodeKind.GOAL)).id
    node = graph.add_node("task", goal).id
    graph.claim_node_for_dispatch(node, "run-a", now=now_iso())
    assert graph.mark_terminal(node, "run-a", NodeStatus.DONE)

    with pytest.raises(ValueError, match="process that claimed"):
        graph.decide_attempt(node, _approve())


def test_archived_node_accepts_but_does_not_reopen(graph: MikadoGraph) -> None:
    _, first, _ = _finished_chain(graph)
    _ = graph.archive_subtree(first)

    with pytest.raises(ValueError, match="archived"):
        graph.decide_attempt(first, _reject())
    graph.decide_attempt(first, _approve())


def test_runner_rejection_that_still_merged_waits_for_a_decision(graph: MikadoGraph) -> None:
    _, first, second = _finished_chain(graph)
    _ = graph.runs.insert_review(first, "reject", "weak test", now_iso())

    (waiting,) = graph.explain_readiness(second)
    assert waiting.blockers[0].state == "done, rejected in review"

    graph.decide_attempt(first, _approve())
    assert graph.explain_readiness(second)[0].ready


def test_runner_review_approval_is_an_acceptance(graph: MikadoGraph) -> None:
    _, first, second = _finished_chain(graph)
    _ = graph.runs.insert_review(first, "approve", "clean", now_iso())

    assert graph.explain_readiness(second)[0].ready


def _mcp_project(root: Path) -> tuple[int, int]:
    project = open_project(root)
    _, first, second = _finished_chain(project.graph)
    project.graph.close()
    return first, second


def test_mcp_review_with_a_reviewer_judges_the_named_attempt(tmp_path: Path) -> None:
    first, _ = _mcp_project(tmp_path)
    root = str(tmp_path)

    with pytest.raises(ValueError, match="reviewer"):
        _ = milknado_deposit_review("run-a", "approve", "ok", root, reviewer="run-a")
    with pytest.raises(ValueError, match="human"):
        _ = milknado_deposit_review("run-a", "approve", "ok", root, reviewer="human:x")
    with pytest.raises(ValueError, match="no node has attempt 'run-z'"):
        _ = milknado_deposit_review("run-z", "approve", "ok", root, reviewer="thread-2")
    accepted = milknado_deposit_review("run-a", "approve", "ok", root, reviewer="thread-2")
    retried = milknado_deposit_review("run-a", "approve", "ok", root, reviewer="thread-2")

    assert accepted == {"run_id": "run-a", "node_id": first, "verdict": "approve"}
    assert retried == accepted


def test_mcp_worker_cannot_name_another_reviewer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = _mcp_project(tmp_path)
    monkeypatch.setenv("MILKNADO_RUN_ID", "run-a")
    monkeypatch.setenv("MILKNADO_PROJECT_ROOT", str(tmp_path))

    with pytest.raises(ValueError, match="does not match injected run"):
        _ = milknado_deposit_review("run-a", "approve", "ok", reviewer="thread-2")


def test_cli_accept_needs_a_human_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = _mcp_project(tmp_path)
    args = ["graph", "accept", str(first), "--project-root", str(tmp_path)]

    piped = CliRunner().invoke(app, args, input="y\n")
    assert piped.exit_code == 1
    assert "interactive terminal" in piped.output

    monkeypatch.setattr("milknado.cli.graph._human_terminal", lambda: True)
    declined = CliRunner().invoke(app, args, input="n\n")
    assert declined.exit_code == 1
    accepted = CliRunner().invoke(app, args, input="y\n")
    assert accepted.exit_code == 0, accepted.output

    graph = MikadoGraph(tmp_path / ".milknado" / "milknado.db")
    assert graph.explain_readiness(second)[0].ready
    review = graph.explain_readiness(first)[0].review
    assert review is not None
    assert review.reviewer.startswith("human:")
    graph.close()


def test_cli_reject_keeps_findings_and_needs_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, _ = _mcp_project(tmp_path)
    monkeypatch.setattr("milknado.cli.graph._human_terminal", lambda: True)
    args = ["graph", "accept", str(first), "--project-root", str(tmp_path)]

    done = CliRunner().invoke(app, [*args, "--reject", "wrong file"], input="y\n")

    assert done.exit_code == 0, done.output
    explained = CliRunner().invoke(
        app, ["graph", "explain", str(first), "--project-root", str(tmp_path)]
    )
    assert "wrong file" in explained.output


def test_cli_accept_is_refused_in_a_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, _ = _mcp_project(tmp_path)
    monkeypatch.setattr("milknado.cli.graph._human_terminal", lambda: True)
    monkeypatch.setitem(os.environ, "MILKNADO_WORKER_CONTEXT", "1")

    refused = CliRunner().invoke(
        app, ["graph", "accept", str(first), "--project-root", str(tmp_path)], input="y\n"
    )

    assert refused.exit_code == 1
