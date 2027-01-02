"""Emergency graph-ops CLI — direct edge mutation outside the plan/roadmap flow."""

from __future__ import annotations

import getpass
import sys
from pathlib import Path
from typing import Annotated, Literal

import typer

from milknado.cli._agent_brief import AGENT_BRIEF
from milknado.cli._helpers import (
    DEFAULT_PROJECT_ROOT,
    console,
    typer_argument,
    typer_option,
)
from milknado.cli._helpers import (
    emit as _emit,
)
from milknado.cli._helpers import (
    ensure_db as _ensure_db,
)
from milknado.cli._helpers import (
    load_or_default as _load_or_default,
)
from milknado.domains.common.readiness import AttemptReview
from milknado.domains.graph import (
    ControllerAuthorizationError,
    GoalReviewDecision,
    GoalReviewDecisionRequest,
    render_dot,
)

edge_app = typer.Typer(name="edge", help="Direct edge operations on the Mikado graph")
graph_app = typer.Typer(name="graph", help="Archive lifecycle operations on the Mikado graph")


@graph_app.command("review")
def review(
    review_id: Annotated[int, typer_argument(help="Pending review ID")],
    decision: Annotated[
        Literal["accepted", "rejected"], typer_argument(help="Decision to record")
    ],
    project_root: Annotated[
        Path, typer_option("--project-root", help="Project root directory")
    ] = DEFAULT_PROJECT_ROOT,
) -> None:
    """Record a goal-review decision from an interactive human terminal."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        console.print("[red]Goal-review decisions require an interactive terminal.[/red]")
        raise typer.Exit(code=1)
    project_root = project_root.resolve()
    config, plugins = _load_or_default(project_root)
    graph = _ensure_db(config, plugins)
    try:
        graph.register_controller_master()
        record = graph.get_goal_review(review_id)
        if record is None:
            console.print(f"[red]Goal review {review_id} does not exist.[/red]")
            raise typer.Exit(code=1)
        console.print(
            f"Review {record.review_id} for goal {record.goal_id}: {record.proposed_change}"
        )
        if not typer.confirm(f"Record {decision} for this review?"):
            console.print("Decision cancelled.")
            raise typer.Exit(code=1)
        identity = getpass.getuser().strip() or "human"
        decided = graph.decide_goal_review(
            GoalReviewDecisionRequest(
                review_id=review_id,
                decision=GoalReviewDecision(decision),
            ),
            decided_by=identity,
        )
        console.print(f"Review {decided.review_id} {decided.decision.value} by {identity}.")
    except (ControllerAuthorizationError, PermissionError, ValueError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None
    finally:
        graph.close()


@graph_app.command("brief")
def brief() -> None:
    """Print a short brief that teaches an agent how to claim, report, and hand over work."""
    typer.echo(AGENT_BRIEF, nl=False)


@graph_app.command("explain")
def explain(
    node_id: Annotated[
        int | None, typer_argument(help="Node ID; omit it to explain every open node")
    ] = None,
    project_root: Annotated[
        Path, typer_option("--project-root", help="Project root directory")
    ] = DEFAULT_PROJECT_ROOT,
) -> None:
    """Say why a node is not ready, what blocks it, and which command to run next."""
    config, plugins = _load_or_default(project_root.resolve())
    graph = _ensure_db(config, plugins)
    try:
        report = graph.explain_readiness(node_id)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from None
    finally:
        graph.close()
    for entry in report:
        typer.echo(f"[{entry.node_id}] {entry.title}: {entry.reason}")
        for blocker in entry.blockers:
            typer.echo(f"    blocked by [{blocker.node_id}] {blocker.title} ({blocker.state})")
            typer.echo(f"        next: {blocker.next_command}")
        if entry.unblocks:
            typer.echo(f"    unblocks: {', '.join(map(str, entry.unblocks))}")
        if entry.review is not None:
            judged = entry.review
            typer.echo(f"    last review: {judged.verdict} by {judged.reviewer}")
            typer.echo(f"        {judged.findings}")
        for item in entry.evidence:
            typer.echo(f"    [{item.node_id}] evidence: {item.kind} {item.ref}")
        if not entry.blockers:
            typer.echo(f"    next: {entry.next_command}")


def _human_terminal() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


@graph_app.command("accept")
def accept(
    node_id: Annotated[int, typer_argument(help="Done node whose result you judged")],
    reject: Annotated[
        str | None, typer_option("--reject", help="Reject instead; give the findings to fix")
    ] = None,
    project_root: Annotated[
        Path, typer_option("--project-root", help="Project root directory")
    ] = DEFAULT_PROJECT_ROOT,
) -> None:
    """Accept a finished node so its dependents can start, or reject it for rework."""
    if not _human_terminal():
        console.print("[red]Acceptance by a human requires an interactive terminal.[/red]")
        raise typer.Exit(code=1)
    config, plugins = _load_or_default(project_root.resolve())
    graph = _ensure_db(config, plugins)
    try:
        _ = graph.register_controller_master()
        node = graph.get_node(node_id)
        if node is None:
            raise ValueError(f"node {node_id} not found")
        verdict = "approve" if reject is None else "reject"
        typer.echo(f"[{node.id}] {node.description} ({node.status.value}, {node.run_id})")
        if not typer.confirm(f"Record {verdict} for this result?"):
            raise typer.Exit(code=1)
        reviewer = f"human:{getpass.getuser().strip() or 'unknown'}"
        review = AttemptReview(node.run_id, reviewer, verdict, reject or "")
        graph.decide_attempt(node_id, review)
        typer.echo(f"Node {node_id}: {verdict} by {reviewer}.")
    except (ControllerAuthorizationError, ValueError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None
    finally:
        graph.close()


@graph_app.command("reclaim")
def reclaim(
    run_id: Annotated[str, typer_argument(help="Attempt whose lease expired")],
    project_root: Annotated[
        Path, typer_option("--project-root", help="Project root directory")
    ] = DEFAULT_PROJECT_ROOT,
) -> None:
    """Free the node of one named attempt after its lease expired."""
    config, plugins = _load_or_default(project_root.resolve())
    graph = _ensure_db(config, plugins)
    try:
        freed = graph.reclaim_expired(run_id)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from None
    finally:
        graph.close()
    typer.echo(f"Reclaimed node {freed.node_id} from {freed.owner}; it is pending again.")


@graph_app.command("archive")
def archive(
    node_id: Annotated[int, typer_argument(help="Subtree root node ID")],
    project_root: Annotated[
        Path, typer_option("--project-root", help="Project root directory")
    ] = DEFAULT_PROJECT_ROOT,
) -> None:
    """Soft-hide an all-DONE subtree (reversible; refuses when any node is live)."""
    project_root = project_root.resolve()
    config, plugins = _load_or_default(project_root)
    graph = _ensure_db(config, plugins)

    try:
        try:
            archived = graph.archive_subtree(node_id)
        except ValueError as e:
            console.print(f"[red]{e}[/red]")
            raise typer.Exit(code=1) from None
        console.print(f"Archived {archived} node(s) under {node_id}")
    finally:
        graph.close()


@graph_app.command("unarchive")
def unarchive(
    node_id: Annotated[int, typer_argument(help="Subtree root node ID")],
    project_root: Annotated[
        Path, typer_option("--project-root", help="Project root directory")
    ] = DEFAULT_PROJECT_ROOT,
) -> None:
    """Restore an archived subtree; refuses while an ancestor stays archived."""
    project_root = project_root.resolve()
    config, plugins = _load_or_default(project_root)
    graph = _ensure_db(config, plugins)

    try:
        try:
            unarchived = graph.unarchive_subtree(node_id)
        except ValueError as e:
            console.print(f"[red]{e}[/red]")
            raise typer.Exit(code=1) from None
        console.print(f"Unarchived {unarchived} node(s) under {node_id}")
    finally:
        graph.close()


@edge_app.command("add")
def add(
    parent_id: Annotated[int, typer_argument(help="Parent node ID")],
    child_id: Annotated[int, typer_argument(help="Child node ID")],
    project_root: Annotated[
        Path, typer_option("--project-root", help="Project root directory")
    ] = DEFAULT_PROJECT_ROOT,
) -> None:
    """Add a prereq edge between two existing nodes, rejecting cycles."""
    project_root = project_root.resolve()
    config, plugins = _load_or_default(project_root)
    graph = _ensure_db(config, plugins)

    try:
        for node_id in (parent_id, child_id):
            if graph.get_node(node_id) is None:
                console.print(f"[red]Node {node_id} does not exist.[/red]")
                raise typer.Exit(code=1)

        try:
            _ = graph.add_edge(parent_id, child_id)
        except ValueError as e:
            console.print(f"[red]{e}[/red]")
            raise typer.Exit(code=1) from None

        console.print(f"Added edge {parent_id} -> {child_id}")
    finally:
        graph.close()


@graph_app.command("export")
def export(
    format: Annotated[Literal["dot"], typer_option("--format", help="Export format")] = "dot",
    out: Annotated[Path | None, typer_option("--out", help="Write output to this path")] = None,
    include_archived: Annotated[
        bool, typer_option("--include-archived", help="Include archived nodes")
    ] = False,
    project_root: Annotated[
        Path, typer_option("--project-root", help="Project root directory")
    ] = DEFAULT_PROJECT_ROOT,
) -> None:
    _ = format
    project_root = project_root.resolve()
    config, plugins = _load_or_default(project_root)
    graph = _ensure_db(config, plugins)
    try:
        nodes = graph.get_all_nodes(include_archived=include_archived)
        children = graph.get_children_map(include_archived=include_archived)
        content = render_dot(nodes, children)
    finally:
        graph.close()

    try:
        _emit(content, out)
    except OSError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None
