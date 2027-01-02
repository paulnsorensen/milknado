"""One blocker check guards claim, the running bypass, and close, and explains itself."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from typer.testing import CliRunner

from milknado.cli import app
from milknado.domains.common import NodeKind, NodeSpec, NodeStatus
from milknado.domains.common.errors import PrerequisitesIncomplete
from milknado.domains.dispatch import now_iso
from milknado.domains.graph import GoalReviewRequest, MikadoGraph
from milknado.mcp.server import milknado_graph_summary
from milknado.mcp.todo import milknado_get_node
from milknado.project import open_project


def _goal_with_chain(graph: MikadoGraph) -> tuple[int, int, int]:
    goal = graph.add_node("goal G", spec=NodeSpec(kind=NodeKind.GOAL)).id
    first = graph.add_node("task A", goal).id
    second = graph.add_node("task B", goal, NodeSpec(prereqs=(first,))).id
    return goal, first, second


def _assert_names_blocker(error: pytest.ExceptionInfo[PrerequisitesIncomplete], node: int) -> None:
    message = str(error.value)
    assert f"{node} 'task A' (pending)" in message
    assert f"milknado_todo_claim(node_id={node})" in message
    assert [blocker.node_id for blocker in error.value.blockers] == [node]


def test_claim_refusal_names_the_blocker_and_the_next_command(graph: MikadoGraph) -> None:
    _, first, second = _goal_with_chain(graph)

    with pytest.raises(PrerequisitesIncomplete) as error:
        _ = graph.claim_node(second, "run-b", now=now_iso())

    _assert_names_blocker(error, first)


@pytest.mark.parametrize("target", [NodeStatus.RUNNING, NodeStatus.DONE])
def test_status_write_cannot_bypass_an_open_prerequisite(
    graph: MikadoGraph, target: NodeStatus
) -> None:
    _, first, second = _goal_with_chain(graph)

    with pytest.raises(PrerequisitesIncomplete) as error:
        _ = graph.set_todo_status(second, target)

    _assert_names_blocker(error, first)
    node = graph.get_node(second)
    assert node is not None
    assert node.status is NodeStatus.PENDING


def test_goal_does_not_close_over_an_open_child(graph: MikadoGraph) -> None:
    goal, _, _ = _goal_with_chain(graph)

    with pytest.raises(PrerequisitesIncomplete, match="'task A'.*'task B'"):
        _ = graph.set_todo_status(goal, NodeStatus.DONE)


def test_subtree_close_counts_the_nodes_it_closes_together(graph: MikadoGraph) -> None:
    goal, _, _ = _goal_with_chain(graph)

    assert graph.set_subtree_status(goal, NodeStatus.DONE) == 3


def test_prerequisite_added_mid_run_blocks_the_completion(graph: MikadoGraph) -> None:
    goal, first, _ = _goal_with_chain(graph)
    assert graph.claim_node(first, "run-a", now=now_iso())
    late = graph.add_node("late", goal).id
    _ = graph.add_edge(first, late)

    assert graph.mark_terminal(first, "run-a", NodeStatus.DONE)

    node = graph.get_node(first)
    assert node is not None
    assert node.status is NodeStatus.BLOCKED


def test_explain_one_node_names_reason_blockers_and_what_it_unblocks(graph: MikadoGraph) -> None:
    goal, first, second = _goal_with_chain(graph)

    (blocked,) = graph.explain_readiness(second)
    (ready,) = graph.explain_readiness(first)

    assert (blocked.ready, [b.node_id for b in blocked.blockers]) == (False, [first])
    assert blocked.reason == "waits for 1 prerequisite"
    assert blocked.next_command == f"milknado_todo_claim(node_id={first})"
    assert (ready.ready, ready.blockers, ready.unblocks) == (True, (), (goal, second))
    assert ready.next_command == f"milknado_todo_claim(node_id={first})"


def test_explain_graph_lists_open_nodes_ready_first(graph: MikadoGraph) -> None:
    goal, first, second = _goal_with_chain(graph)
    done = graph.add_node("finished").id
    _ = graph.set_todo_status(done, NodeStatus.DONE)

    report = graph.explain_readiness()

    assert [entry.node_id for entry in report] == [first, goal, second]
    assert [entry.node_id for entry in report if entry.ready] == [
        node.id for node in graph.get_ready_nodes()
    ]


def test_explain_reports_reasons_other_than_prerequisites(graph: MikadoGraph) -> None:
    goal, first, _ = _goal_with_chain(graph)
    stub = graph.add_node("stub", goal, NodeSpec(kind=NodeKind.GOAL)).id
    assert graph.claim_node(first, "run-a", now=now_iso())

    (running,) = graph.explain_readiness(first)
    (undecomposed,) = graph.explain_readiness(stub)
    _ = graph.request_goal_review(
        GoalReviewRequest(goal, "r1", "evidence", "change", reviewer="reviewer")
    )
    (paused,) = graph.explain_readiness(stub)

    assert running.reason == "already running as run-a"
    assert undecomposed.reason == "goal has no child nodes yet"
    assert paused.reason.startswith("paused by goal review")
    assert "milknado graph review" in paused.next_command


def test_mcp_explain_answers_on_the_existing_read_tools(tmp_path: Path) -> None:
    project = open_project(tmp_path)
    _, first, second = _goal_with_chain(project.graph)
    project.graph.close()

    node = milknado_get_node(second, explain=True, project_root=str(tmp_path))
    summary = milknado_graph_summary(explain=True, project_root=str(tmp_path))

    readiness = cast(dict[str, object], node["readiness"])
    assert readiness["next_command"] == f"milknado_todo_claim(node_id={first})"
    assert cast(list[dict[str, object]], readiness["blockers"])[0]["title"] == "task A"
    assert "readiness" not in milknado_get_node(second, project_root=str(tmp_path))
    assert [entry["node_id"] for entry in summary.get("readiness", [])][0] == first


def test_explain_rejects_an_unknown_node(graph: MikadoGraph) -> None:
    with pytest.raises(ValueError, match="node 99 not found"):
        _ = graph.explain_readiness(99)


def test_cli_explain_prints_the_blocker_and_the_next_command(tmp_path: Path) -> None:
    project = open_project(tmp_path)
    _, first, second = _goal_with_chain(project.graph)
    project.graph.close()

    one = CliRunner().invoke(
        app, ["graph", "explain", str(second), "--project-root", str(tmp_path)]
    )
    whole = CliRunner().invoke(app, ["graph", "explain", "--project-root", str(tmp_path)])
    missing = CliRunner().invoke(app, ["graph", "explain", "99", "--project-root", str(tmp_path)])

    assert one.exit_code == 0, one.output
    assert f"[{second}] task B: waits for 1 prerequisite" in one.output
    assert f"blocked by [{first}] task A (pending)" in one.output
    assert f"next: milknado_todo_claim(node_id={first})" in one.output
    assert f"[{first}] task A: ready" in whole.output
    assert missing.exit_code == 1
    assert "node 99 not found" in missing.output
