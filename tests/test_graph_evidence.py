"""A result carries typed references, tied to the attempt that a reviewer judges."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from typer.testing import CliRunner

from milknado.cli import app
from milknado.domains.common import NodeKind, NodeSpec, NodeStatus
from milknado.domains.common.evidence import EvidenceRef, parse_evidence
from milknado.domains.common.readiness import AttemptReview
from milknado.domains.dispatch import make_run_id, now_iso
from milknado.domains.graph import MikadoGraph
from milknado.domains.graph._task_attempt_models import StartTaskAttempt
from milknado.mcp._core import open_graph
from milknado.mcp.run import milknado_deposit_result
from milknado.mcp.server import milknado_graph_summary
from milknado.mcp.todo import milknado_get_node

_SHA = "d5ab7c29991689613098a0e2d8857798a884b241"
_PR = "https://github.com/example/repo/pull/7"
_COMMIT = EvidenceRef(kind="commit", ref=_SHA)
_PULL = EvidenceRef(kind="pull_request", ref=_PR)


def _chain(graph: MikadoGraph) -> tuple[int, int]:
    goal = graph.add_node("goal G", spec=NodeSpec(kind=NodeKind.GOAL)).id
    first = graph.add_node("task A", goal).id
    return first, graph.add_node("task B", goal, NodeSpec(prereqs=(first,))).id


def _start(graph: MikadoGraph, node_id: int, run_id: str) -> None:
    assert graph.claim_node(node_id, run_id, now=now_iso())
    graph.runs.start(run_id, node_id, "", now_iso(), None)


def _refs(graph: MikadoGraph, node_id: int) -> list[tuple[int, str, str]]:
    (report,) = graph.explain_readiness(node_id)
    return [(item.node_id, item.kind, item.ref) for item in report.evidence]


def test_accepted_evidence_reaches_the_dependent(graph: MikadoGraph) -> None:
    first, second = _chain(graph)
    _start(graph, first, "run-a")
    _ = graph.deposit_result("run-a", "done", (_COMMIT, _PULL))
    _ = graph.deposit_result("run-a", "done", (_COMMIT,))
    assert graph.mark_terminal(first, "run-a", NodeStatus.DONE)

    expected = [(first, "commit", _SHA), (first, "pull_request", _PR)]
    assert _refs(graph, first) == expected
    assert _refs(graph, second) == []

    graph.decide_attempt(first, AttemptReview("run-a", "reviewer", "approve", "ok"))

    assert _refs(graph, second) == expected
    assert graph.runs.latest_message("run-a", "result") == "done"
    with pytest.raises(ValueError, match="already accepted"):
        _ = graph.deposit_result("run-a", "more", (_COMMIT,))


def test_deposit_from_a_run_that_lost_the_node_is_refused(graph: MikadoGraph) -> None:
    first, _ = _chain(graph)
    _start(graph, first, "run-a")
    assert graph.release(first, "run-a")

    with pytest.raises(ValueError, match=f"run 'run-a' no longer owns node {first}"):
        _ = graph.deposit_result("run-a", "late", (_COMMIT,))

    _start(graph, first, "run-b")
    with pytest.raises(ValueError, match="no longer owns"):
        _ = graph.deposit_result("run-a", "late", ())
    with pytest.raises(ValueError, match="run 'run-z' not found"):
        _ = graph.deposit_result("run-z", "late", ())
    assert graph.runs.latest_message("run-a", "result") is None
    assert _refs(graph, first) == []


def test_worker_run_of_an_owned_attempt_deposits_for_the_owner(graph: MikadoGraph) -> None:
    first, _ = _chain(graph)
    assert graph.claim_node(first, "owner-run", now=now_iso())
    _ = graph.task_attempts.start(StartTaskAttempt(first, "attempt-1", "owner-run"))
    graph.runs.start("worker-run", first, "", now_iso(), None, attempt_id="attempt-1")

    _ = graph.deposit_result("worker-run", "done", (_COMMIT,))

    (report,) = graph.explain_readiness(first)
    assert [item.attempt_id for item in report.evidence] == ["owner-run"]


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        ({"kind": "commit", "ref": "main"}, "commit"),
        ({"kind": "pull_request", "ref": "#7"}, "pull_request"),
        ({"kind": "handoff", "ref": " "}, "handoff"),
        ({"kind": "handoff", "ref": "x\x1b[2J"}, "handoff"),
        ({"kind": "transcript", "ref": "x" * 2001}, "2000"),
        ({"kind": "rumour", "ref": "x"}, "rumour"),
        ({"kind": "commit"}, "ref"),
        ({"kind": "handoff", "ref": "x", "extra": "y"}, "extra"),
    ],
)
def test_malformed_evidence_is_refused(raw: dict[str, str], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        _ = parse_evidence([raw])


def test_opaque_references_are_kept_verbatim() -> None:
    raw = [
        {"kind": "transcript", "ref": "t3://env-1/thread-2"},
        {"kind": "handoff", "ref": "handoff:42"},
    ]
    assert [item.ref for item in parse_evidence(raw)] == ["t3://env-1/thread-2", "handoff:42"]


def test_deposit_and_explain_through_the_tools(tmp_path: Path) -> None:
    graph, _cfg = open_graph(tmp_path)
    first, _ = _chain(graph)
    run_id = make_run_id(first)
    _start(graph, first, run_id)
    graph.close()
    root = str(tmp_path)
    raw = [{"kind": "commit", "ref": _SHA}, {"kind": "pull_request", "ref": _PR}]

    def call(tool: object, **kwargs: object) -> dict[str, object]:
        return cast(Callable[..., dict[str, object]], getattr(tool, "fn", tool))(**kwargs)

    with pytest.raises(ValueError, match="commit"):
        bad = [{"kind": "commit", "ref": "HEAD"}]
        _ = call(
            milknado_deposit_result, run_id=run_id, payload="x", evidence=bad, project_root=root
        )
    _ = call(
        milknado_deposit_result, run_id=run_id, payload="done", evidence=raw, project_root=root
    )

    node = call(milknado_get_node, node_id=first, explain=True, project_root=root)
    summary = call(milknado_graph_summary, explain=True, project_root=root)
    assert _SHA in json.dumps(node["readiness"])
    assert _PR in json.dumps(summary["readiness"])
    shown = CliRunner().invoke(app, ["graph", "explain", str(first), "--project-root", root])
    assert f"evidence: commit {_SHA}" in shown.output
