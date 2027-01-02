"""Shared graph test helper — a single justified private-attribute seam.

Test files across the graph cluster reach into ``MikadoGraph._conn`` to run
raw SQL assertions the public API doesn't expose. Aliasing that access here
keeps the justified pyright suppression to one line instead of scattering
file-wide directives.
"""

from __future__ import annotations

import sqlite3
from threading import RLock

from milknado.domains.graph import MikadoGraph


def graph_conn(graph: MikadoGraph) -> sqlite3.Connection:
    return graph._conn  # pyright: ignore[reportPrivateUsage]


def graph_raw_conn(graph: MikadoGraph) -> sqlite3.Connection | None:
    return graph._raw_conn  # pyright: ignore[reportPrivateUsage]


def graph_close_stack(graph: MikadoGraph) -> list[str] | None:
    return graph._close_stack  # pyright: ignore[reportPrivateUsage]


def graph_is_closed(graph: MikadoGraph) -> bool:
    return graph._closed  # pyright: ignore[reportPrivateUsage]


def graph_lock(graph: MikadoGraph) -> RLock:
    return graph._lock  # pyright: ignore[reportPrivateUsage]


def accept(graph: MikadoGraph, node_id: int) -> None:
    """Record the approval that a done node needs before it satisfies its dependents."""
    _ = graph.runs.insert_review(node_id, "approve", "ok", "2026-01-01T00:00:00+00:00")


def complete_and_accept(graph: MikadoGraph, node_id: int) -> None:
    graph.mark_running(node_id)
    graph.mark_done(node_id)
    accept(graph, node_id)


def accept_finished_results(graph: MikadoGraph) -> int:
    """Accept each result that holds back a dependent; return how many were waiting."""
    waiting = {
        blocker.node_id
        for entry in graph.explain_readiness()
        for blocker in entry.blockers
        if blocker.state == "done, awaiting acceptance"
    }
    for node_id in waiting:
        accept(graph, node_id)
    return len(waiting)


def approve_each_result(graph: MikadoGraph) -> None:
    """Stand in for a reviewer that approves each result as soon as the node is done."""
    _ = graph_conn(graph).execute(
        "CREATE TEMP TRIGGER instant_reviewer AFTER UPDATE OF status ON main.nodes "
        + "WHEN NEW.status = 'done' BEGIN INSERT INTO node_reviews "
        + "(node_id, round, verdict, findings, created_at, attempt_id, reviewer) "
        + "SELECT NEW.id, COALESCE(MAX(round), 0) + 1, 'approve', 'ok', 'now', NEW.run_id, 'r' "
        + "FROM node_reviews WHERE node_id = NEW.id; END"
    )
