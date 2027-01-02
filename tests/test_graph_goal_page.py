"""The self-contained HTML page of the live graph: pure renderer and CLI entrypoint."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from milknado.cli import app
from milknado.domains.common import (
    MikadoEdge,
    MikadoNode,
    NodeKind,
    NodeSpec,
    NodeStatus,
    default_config,
)
from milknado.domains.graph import (
    GoalReviewDecision,
    GoalReviewRecord,
    GoalReviewRequest,
    GraphSnapshot,
    MikadoGraph,
    ObserverSnapshot,
)

_TAKEN_AT = datetime(2027, 1, 2, 3, 4, 5, tzinfo=UTC)
_HOST_LIMIT = 512_000
_RUNNING, _DONE = NodeStatus.RUNNING, NodeStatus.DONE

runner = CliRunner()


def _node(
    node_id: int,
    parent_id: int | None = None,
    status: NodeStatus = NodeStatus.PENDING,
    description: str | None = None,
) -> MikadoNode:
    return MikadoNode(
        id=node_id,
        description=description or f"node {node_id}",
        status=status,
        parent_id=parent_id,
        kind=NodeKind.GOAL if parent_id is None else NodeKind.TASK,
        run_id=f"run-{node_id}" if status is _RUNNING else None,
    )


def _page(
    nodes: list[MikadoNode],
    requires: tuple[tuple[int, int], ...] = (),
    ready: tuple[int, ...] = (),
    reviews: tuple[GoalReviewRecord, ...] = (),
) -> str:
    tree = [(node.parent_id, node.id) for node in nodes if node.parent_id is not None]
    edges = tuple(MikadoEdge(parent, child) for parent, child in (*tree, *requires))
    graph = GraphSnapshot(tuple(nodes), edges, ())
    return ObserverSnapshot(
        (), "", 0, 0, 0, 0, graph, pending_goal_reviews=reviews, ready_node_ids=ready
    ).render_page(_TAKEN_AT)


def _row(page: str, node_id: int) -> str:
    """Return the markup of one node row, without the rows of its children."""
    rows = re.findall(r'<div class="row">.*?</div></div>', page)
    return next(row for row in rows if f'<span class="id">#{node_id}</span>' in row)


def _review(goal_id: int, affected: tuple[int, ...] | None) -> GoalReviewRecord:
    return GoalReviewRecord(
        7, goal_id, "r1", "why", "what", GoalReviewDecision.PENDING, affected, "me", "", None, None
    )


def test_sibling_prerequisite_blocks_only_the_dependent() -> None:
    page = _page([_node(1), _node(2, 1, _RUNNING, "Draft"), _node(3, 1)], requires=((3, 2),))

    assert "blocked by #2 Draft" in _row(page, 3)
    assert ">waiting<" in _row(page, 3)
    assert "blocked by" not in _row(page, 2)
    assert "run run-2" in _row(page, 2)
    assert "blocked by its own children #2, #3" in _row(page, 1)
    assert "1 running · 2 waiting" in page
    assert "Snapshot 2027-01-02 03:04:05 UTC" in page


def test_done_prerequisite_does_not_block() -> None:
    page = _page([_node(1), _node(2, 1, _DONE), _node(3, 1)], requires=((3, 2),), ready=(3,))

    assert ">ready<" in _row(page, 3)
    assert "blocked by" not in _row(page, 3)


def test_done_subtree_is_collapsed_after_open_siblings() -> None:
    nodes = [_node(1), _node(2, 1, _DONE), _node(3, 2, _DONE), _node(4, 1, _RUNNING)]
    page = _page(nodes)

    visible, closed = page.split("<details><summary>2 done</summary>")
    assert "#4</span>" in visible
    assert "#2</span>" in closed and "#3</span>" in closed
    assert page.count("<details") == 1
    assert "<details open" not in page


def test_done_parent_of_open_work_stays_visible() -> None:
    page = _page([_node(1, status=_DONE), _node(2, 1, _RUNNING)])

    assert "<details" not in page


def test_graph_text_renders_as_text() -> None:
    hostile = '<script>alert(1)</script> "&\n<img src=x>'
    page = _page(
        [_node(1), _node(2, 1, NodeStatus.FAILED, hostile), _node(3, 1)], requires=((3, 2),)
    )

    assert "<script" not in page and "<img" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt; &quot;&amp; &lt;img src=x&gt;" in _row(page, 2)
    assert "blocked by #2 &lt;script&gt;" in _row(page, 3)


def test_pending_review_marks_the_goal_and_names_the_paused_nodes() -> None:
    nodes = [_node(1, status=_DONE), _node(2, 1), _node(3, 2), _node(4, 1)]

    scoped = _page(nodes, ready=(4,), reviews=(_review(1, (2,)),))
    unbounded = _page(nodes, reviews=(_review(1, None),))

    assert "review 7 pending" in _row(scoped, 1)
    assert "1 in review" in scoped
    assert "paused by pending review 7 of #1" in _row(scoped, 3)
    assert "paused" not in _row(scoped, 4)
    assert "paused by pending review 7 of #1" in _row(unbounded, 4)


def test_long_reasons_and_titles_are_cut() -> None:
    children = [_node(n, 1) for n in range(2, 10)]
    nodes = [_node(1), *children, _node(20, None, description="x" * 500)]
    page = _page(nodes, requires=tuple((20, n) for n in range(2, 10)))

    assert "blocked by its own children #2, #3, #4, #5, #6 and 3 more" in _row(page, 1)
    assert "blocked by 3 more" in _row(page, 20)
    assert "x" * 119 + "…" in page and "x" * 120 not in page


def test_page_cap_keeps_urgent_nodes_and_counts_the_rest() -> None:
    hostile = '"' * 500
    goals = [_node(n, description=hostile) for n in range(1, 21)]
    tasks = [_node(n, n % 20 + 1, _DONE, hostile) for n in range(21, 2000)]
    last = _node(2000, 20, _RUNNING, hostile)
    requires = tuple((n, task.id) for n in range(1, 21) for task in tasks[:50])

    page = _page([*goals, *tasks, last], requires)

    assert len(page) < _HOST_LIMIT
    shown = page.count('<div class="row">')
    assert 0 < shown <= 300
    assert f"{2000 - shown} more not shown" in page
    assert "run run-2000" in _row(page, 2000)


def test_character_cap_holds_when_every_row_is_as_long_as_possible() -> None:
    hostile = '"' * 500
    nodes = [_node(n, description=hostile) for n in range(1, 2001)]
    requires = tuple((n, m) for n in range(7, 2001) for m in range(n - 6, n))

    page = _page(nodes, requires)

    shown = page.count('<div class="row">')
    assert 400_000 < len(page) < _HOST_LIMIT
    assert f"{2000 - shown} more not shown" in page


def test_unreachable_and_too_deep_nodes_are_counted_not_dropped() -> None:
    cycle = [_node(1, 2), _node(2, 1)]
    chain = [_node(10), *(_node(n, n - 1) for n in range(11, 2000))]

    page = _page([*cycle, *chain])

    assert page.count('<div class="row">') == 40
    assert "1952 more not shown" in page


def test_page_follows_the_host_frame_rules() -> None:
    page = _page([])

    assert page.startswith("<!doctype html>") and page.endswith("</html>\n")
    assert "No nodes in the graph" in page
    assert not re.search(r"<script|<link|https?:|url\(|@import|\d(vh|vb|vmax)|height:100%", page)
    assert not re.search(r"var\(--(?!dot)[\w-]+\)", page), "a theme variable has no fallback"
    assert not re.search(r"(html|body|\.graph)\{[^}]*background", page)


def test_snapshot_without_a_graph_is_rejected() -> None:
    with pytest.raises(ValueError, match="no graph"):
        _ = ObserverSnapshot((), "", 0, 0, 0, 0).render_page(_TAKEN_AT)


def _project(tmp_path: Path) -> Path:
    """Seed goal G with A running, B that needs A, and a goal whose only child is archived."""
    _ = runner.invoke(app, ["init", str(tmp_path)])
    db_path = default_config(tmp_path).db_path
    graph = MikadoGraph(db_path)
    goal = graph.add_node("G", spec=NodeSpec(kind=NodeKind.GOAL))
    first = graph.add_node("A", parent_id=goal.id)
    second = graph.add_node("B", parent_id=goal.id)
    _ = graph.add_edge(second.id, first.id)
    sub_goal = graph.add_node("sub", parent_id=goal.id, spec=NodeSpec(kind=NodeKind.GOAL))
    old = graph.add_node("old", parent_id=sub_goal.id)
    graph.mark_running(old.id)
    graph.mark_done(old.id)
    _ = graph.archive_subtree(old.id)
    graph.mark_running(first.id)
    graph.close()
    return db_path


def test_command_writes_the_page_and_agrees_with_graph_readiness(tmp_path: Path) -> None:
    db_path = _project(tmp_path)
    before = db_path.read_bytes()
    output = tmp_path / "graph.html"

    result = runner.invoke(
        app, ["graph", "html", "--project-root", str(tmp_path), "--output", str(output)]
    )

    assert result.exit_code == 0, result.output
    page = output.read_text(encoding="utf-8")
    assert "blocked by #2 A" in _row(page, 3)
    assert ">ready<" in _row(page, 4), "a goal whose children are all archived is ready"
    assert "#5</span>" not in page
    assert db_path.read_bytes() == before
    graph = MikadoGraph(db_path)
    ready = [node.id for node in graph.get_ready_nodes()]
    graph.close()
    assert ready == [4]


def test_command_shows_a_durable_pending_review_on_stdout(tmp_path: Path) -> None:
    db_path = _project(tmp_path)
    graph = MikadoGraph(db_path)
    _ = graph.request_goal_review(GoalReviewRequest(1, "r1", "evidence", "change", (4,), "me"))
    graph.close()

    result = runner.invoke(app, ["graph", "html", "--project-root", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("<!doctype html>")
    assert "review 1 pending" in _row(result.stdout, 1)
    assert "paused by pending review 1 of #1" in _row(result.stdout, 4)


def test_command_reports_a_missing_database_without_creating_it(tmp_path: Path) -> None:
    result = runner.invoke(app, ["graph", "html", "--project-root", str(tmp_path)])

    assert result.exit_code == 1
    assert "Cannot render the graph" in result.stderr
    assert result.stdout == ""
    assert not default_config(tmp_path).db_path.exists()
