"""Pure-function tests for the prepend param on render_brief."""

from __future__ import annotations

from pathlib import Path

from milknado.adapters.loop import _build_loop_content  # pyright: ignore[reportPrivateUsage]
from milknado.domains.common import NodeKind, NodeSpec
from milknado.domains.dispatch import render_brief
from milknado.domains.graph import MikadoGraph


def test_render_brief_prepends_when_set(tmp_path: Path) -> None:
    graph = MikadoGraph(tmp_path / "g.db")
    try:
        node = graph.add_node("do thing")
        node_id = node.id
        brief = render_brief(graph, node_id, prepend="### House rule: run just build.")
    finally:
        graph.close()
    assert brief.startswith("### House rule: run just build.")
    # Original task heading still present after the prepend.
    assert "# Task: do thing" in brief


def test_render_brief_omits_prepend_when_none(tmp_path: Path) -> None:
    graph = MikadoGraph(tmp_path / "g.db")
    try:
        node = graph.add_node("do thing")
        node_id = node.id
        brief = render_brief(graph, node_id)
    finally:
        graph.close()
    assert brief.startswith("# Task: do thing")


def test_render_brief_review_flavor_uses_review_instructions(tmp_path: Path) -> None:
    graph = MikadoGraph(tmp_path / "g.db")
    try:
        node = graph.add_node("review the diff", spec=NodeSpec(flavor="review"))
        brief = render_brief(graph, node.id)
    finally:
        graph.close()
    assert brief.startswith("# Review: review the diff")
    assert "## Work under review" in brief
    assert "severity-grouped findings report" in brief
    assert "Relevant files" not in brief


def test_render_brief_plate_flavor_uses_plate_instructions(tmp_path: Path) -> None:
    graph = MikadoGraph(tmp_path / "g.db")
    try:
        node = graph.add_node("ship it", spec=NodeSpec(flavor="plate"))
        brief = render_brief(graph, node.id)
    finally:
        graph.close()
    assert brief.startswith("# Plate: ship it")
    assert "## Work to publish" in brief
    assert "terminal plating task" in brief
    assert "`gh` is authenticated in this environment without" in brief


def test_render_brief_embeds_own_spec_path(tmp_path: Path) -> None:
    graph = MikadoGraph(tmp_path / "g.db")
    try:
        node = graph.add_node("do thing", spec=NodeSpec(artifact_path=".cheese/specs/foo.md"))
        brief = render_brief(graph, node.id)
    finally:
        graph.close()
    assert "## Spec" in brief
    assert "- .cheese/specs/foo.md" in brief


def test_render_brief_embeds_ancestor_goal_spec_path(tmp_path: Path) -> None:
    graph = MikadoGraph(tmp_path / "g.db")
    try:
        goal = graph.add_node(
            "ship the feature",
            spec=NodeSpec(kind=NodeKind.GOAL, artifact_path=".cheese/specs/feature.md"),
        )
        task = graph.add_node("do the subtask", parent_id=goal.id)
        brief = render_brief(graph, task.id)
    finally:
        graph.close()
    assert "## Spec" in brief
    assert "- .cheese/specs/feature.md" in brief


def test_render_brief_omits_spec_section_when_absent(tmp_path: Path) -> None:
    graph = MikadoGraph(tmp_path / "g.db")
    try:
        node = graph.add_node("do thing")
        brief = render_brief(graph, node.id)
    finally:
        graph.close()
    assert "## Spec" not in brief


def test_loop_wraps_the_same_rendered_brief_with_flavor_prepend(tmp_path: Path) -> None:
    graph = MikadoGraph(tmp_path / "g.db")
    try:
        goal = graph.add_node("ship the feature", spec=NodeSpec(kind=NodeKind.GOAL))
        task = graph.add_node("do the subtask", parent_id=goal.id)
        graph.files.claim(task.id, ["src/milknado/brief.py"])
        brief = render_brief(graph, task.id, prepend="### Flavor rule: work narrowly.")
    finally:
        graph.close()

    loop_content = _build_loop_content(brief, ())
    assert brief in loop_content
    assert loop_content.index("### Flavor rule:") < loop_content.index("# Task: do the subtask")
    assert "## Quality Gates" in loop_content
    assert "## Completion" in loop_content
