"""Bounded read-only projection for durable run observers."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

import msgspec

import milknado.domains.graph._dispatch_readiness as _dispatch_readiness
import milknado.domains.graph._goal_review as _goal_review
from milknado.domains.common.session import SessionView
from milknado.domains.graph._command_records import utc_iso
from milknado.domains.graph._goal_outline import build_goal_outline
from milknado.domains.graph._goal_page import render_goal_page
from milknado.domains.graph._run_persistence import RUN_TOTALS_SQL, run_row_to_dict
from milknado.domains.graph._session_persistence import view_session
from milknado.domains.graph.goal_review import GoalReviewRecord
from milknado.domains.graph.snapshot import (
    connect_readonly,
    read_graph_snapshot_connection,
    read_node_detail_connection,
)
from milknado.domains.graph.snapshot_models import GraphSnapshot, NodeDetailResponse

_NODE_DETAIL_DEFAULT_LIMIT = 50
_MAX_PENDING_GUIDANCE = 64


class DurableRun(msgspec.Struct, frozen=True):
    run_id: str
    node_id: int
    description: str
    status: Literal["running", "done", "failed", "stopped"]
    pid: int | None
    log_path: str
    started_at: str
    ended_at: str | None
    timed_out: bool
    exit_code: int | None
    error: str | None
    timeout_seconds: int | None
    detail: str | None
    rebased: bool | None
    pending_guidance: tuple[str, ...] = ()
    session: SessionView = SessionView()


@dataclass(frozen=True, slots=True)
class ObserverSnapshot:
    runs: tuple[DurableRun, ...]
    goal: str
    available: int
    completed: int
    failed: int
    stopped: int
    graph: GraphSnapshot | None = None
    node: NodeDetailResponse | None = None
    graph_revision: int | None = None
    pending_goal_reviews: tuple[GoalReviewRecord, ...] = ()
    ready_node_ids: tuple[int, ...] = ()

    def render_page(self, taken_at: datetime) -> str:
        """Render the observed graph as one self-contained HTML document."""
        if self.graph is None:
            raise ValueError("the observer snapshot holds no graph")
        outline = build_goal_outline(self.graph, self.ready_node_ids, self.pending_goal_reviews)
        return render_goal_page(outline, taken_at)


def _pending_guidance(conn: sqlite3.Connection, run_id: str) -> tuple[str, ...]:
    """Read deliverable guidance; the read-only observer filters expiry instead of writing it."""
    query = (
        "SELECT action, text FROM session_commands "
        "WHERE run_id = ? AND status = 'queued' AND expires_at > ? "
        "AND action IN ('steer', 'follow_up') "
        "ORDER BY admission_seq LIMIT ?"
    )
    params = (run_id, utc_iso(None), _MAX_PENDING_GUIDANCE)
    rows: list[sqlite3.Row] = conn.execute(query, params).fetchall()
    return tuple(cast(str, row[1]) or cast(str, row[0]) for row in rows)


def _durable_status(
    status: str, error: str | None
) -> Literal["running", "done", "failed", "stopped"]:
    if status == "failed" and error == "cancelled":  # a stop persists as a cancelled failure
        return "stopped"
    return cast(Literal["running", "done", "failed"], status)


def _durable_run(conn: sqlite3.Connection, row: sqlite3.Row) -> DurableRun:
    record = run_row_to_dict(row)
    running = record["status"] == "running"
    session = view_session(conn, record["run_id"], active=running)
    return DurableRun(
        run_id=record["run_id"],
        node_id=record["node_id"],
        description=cast(str, row["description"]),
        status=_durable_status(record["status"], record["error"]),
        pid=record["pid"],
        log_path=record["log_path"],
        started_at=record["started_at"],
        ended_at=record["ended_at"],
        timed_out=record["timed_out"],
        exit_code=record["exit_code"],
        error=record["error"],
        timeout_seconds=record["timeout_seconds"],
        detail=record["detail"],
        rebased=record["rebased"],
        pending_guidance=_pending_guidance(conn, record["run_id"]) if running else (),
        session=session,
    )


def _durable_runs(conn: sqlite3.Connection, limit: int) -> tuple[DurableRun, ...]:
    rows: list[sqlite3.Row] = conn.execute(
        "SELECT r.*, n.description FROM runs r JOIN nodes n ON n.id = r.node_id "
        + "WHERE n.archived_at IS NULL ORDER BY r.started_at DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return tuple(_durable_run(conn, row) for row in rows)


def _run_totals(conn: sqlite3.Connection) -> tuple[int, int, int]:
    row = cast(
        sqlite3.Row,
        conn.execute(RUN_TOTALS_SQL).fetchone(),
    )
    return cast(int, row[0]), cast(int, row[1]), cast(int, row[2])


def _goal_description(conn: sqlite3.Connection) -> str:
    row = cast(
        "sqlite3.Row | None",
        conn.execute(
            "SELECT description FROM nodes "
            + "WHERE id NOT IN (SELECT DISTINCT child_id FROM edges) "
            + "AND archived_at IS NULL ORDER BY id LIMIT 1"
        ).fetchone(),
    )
    return row[0] if row is not None else ""


def _available_count(conn: sqlite3.Connection) -> int:
    return _dispatch_readiness.dispatchable_count(conn)


def read_observer_node_snapshot(  # noqa: PLR0913 - node response fence and page share one read
    db_path: Path,
    node_id: int,
    request_generation: int = 0,
    page: int = 0,
    limit: int = _NODE_DETAIL_DEFAULT_LIMIT,
    session_event_page: int = 0,
) -> NodeDetailResponse:
    conn = connect_readonly(db_path)
    try:
        _ = conn.execute("BEGIN")
        return read_node_detail_connection(
            conn, node_id, request_generation, page, limit, session_event_page
        )
    finally:
        conn.rollback()
        conn.close()


def _graph_revision(conn: sqlite3.Connection) -> int:
    row = cast(
        sqlite3.Row, conn.execute("SELECT revision FROM graph_revision WHERE id = 1").fetchone()
    )
    return cast(int, row[0])


def read_observer_snapshot_connection(  # noqa: PLR0913 - observer and detail fences share one transaction
    conn: sqlite3.Connection,
    limit: int = 50,
    *,
    node_id: int | None = None,
    request_generation: int = 0,
    page: int = 0,
    node_limit: int = _NODE_DETAIL_DEFAULT_LIMIT,
    session_event_page: int = 0,
    cached_graph: GraphSnapshot | None = None,
    cached_graph_revision: int | None = None,
) -> ObserverSnapshot:
    if not 0 <= limit <= 100:
        raise ValueError("limit must be between 0 and 100")
    _ = conn.execute("BEGIN")
    try:
        available = _available_count(conn)
        revision = _graph_revision(conn)
        completed, failed, stopped = _run_totals(conn)
        graph = (
            cached_graph
            if cached_graph is not None and revision == cached_graph_revision
            else read_graph_snapshot_connection(conn)
        )
        node = (
            read_node_detail_connection(
                conn, node_id, request_generation, page, node_limit, session_event_page
            )
            if node_id is not None
            else None
        )
        return ObserverSnapshot(
            runs=_durable_runs(conn, limit),
            goal=_goal_description(conn),
            available=available,
            completed=completed,
            failed=failed,
            stopped=stopped,
            graph=graph,
            node=node,
            graph_revision=revision,
            pending_goal_reviews=_goal_review.pending_goal_reviews(conn),
            ready_node_ids=tuple(_dispatch_readiness.ready_node_ids(conn)),
        )
    finally:
        conn.rollback()


def read_observer_snapshot(  # noqa: PLR0913 - observer and detail fences share one transaction
    db_path: Path,
    limit: int = 50,
    *,
    node_id: int | None = None,
    request_generation: int = 0,
    page: int = 0,
    node_limit: int = _NODE_DETAIL_DEFAULT_LIMIT,
    session_event_page: int = 0,
    cached_graph: GraphSnapshot | None = None,
    cached_graph_revision: int | None = None,
    connection: sqlite3.Connection | None = None,
) -> ObserverSnapshot:
    conn = connection or connect_readonly(db_path)
    try:
        return read_observer_snapshot_connection(
            conn,
            limit,
            node_id=node_id,
            request_generation=request_generation,
            page=page,
            node_limit=node_limit,
            session_event_page=session_event_page,
            cached_graph=cached_graph,
            cached_graph_revision=cached_graph_revision,
        )
    finally:
        if connection is None:
            conn.close()


__all__ = [
    "DurableRun",
    "GraphSnapshot",
    "NodeDetailResponse",
    "ObserverSnapshot",
    "read_observer_node_snapshot",
    "read_observer_snapshot",
    "read_observer_snapshot_connection",
]
