"""Accept or reject the result of one finished attempt."""

from __future__ import annotations

import os
import sqlite3
from datetime import UTC, datetime

import milknado.domains.graph._reads as _reads
from milknado.domains.common import MikadoNode, NodeStatus
from milknado.domains.common.readiness import AttemptReview
from milknado.domains.graph._node_claims import same_owner
from milknado.domains.graph._node_reviews import append_review, latest_review
from milknado.domains.graph._pipeline import StatusPipeline
from milknado.domains.graph._sqlite_rows import as_tuple, fetchone

REJECT = "reject"


def attempt_node_id(conn: sqlite3.Connection, attempt_id: str) -> int:
    """Return the node that the attempt worked on, also after a rejection reopened it."""
    row = fetchone(
        conn,
        "SELECT id FROM nodes WHERE run_id = ? "
        + "UNION ALL SELECT node_id FROM node_reviews WHERE attempt_id = ? LIMIT 1",
        (attempt_id, attempt_id),
    )
    if row is None:
        raise ValueError(f"no node has attempt {attempt_id!r} as its latest attempt")
    node_id = as_tuple(row)[0]
    assert isinstance(node_id, int)
    return node_id


def rejection_findings(conn: sqlite3.Connection, node_id: int) -> str | None:
    """Return the findings of the latest decision when it was a rejection."""
    latest = latest_review(conn, node_id)
    return latest.findings if latest is not None and latest.verdict == REJECT else None


def _assert_independent(conn: sqlite3.Connection, node: MikadoNode, reviewer: str) -> None:
    """Refuse a decision from the worker that did the work."""
    if not reviewer.strip():
        raise ValueError("a decision needs the reviewer's identity")
    own_run = fetchone(
        conn, "SELECT 1 FROM runs WHERE run_id = ? AND node_id = ?", (reviewer, node.id)
    )
    same = reviewer == node.run_id or same_owner(conn, node.run_id, reviewer)
    if same or own_run is not None:
        raise ValueError(
            f"reviewer {reviewer!r} did the work on node {node.id}; another run, another owner, "
            + f"or a human (milknado graph accept {node.id}) must decide"
        )
    if node.pid is not None and node.pid == os.getpid():
        raise ValueError(
            f"reviewer {reviewer!r} uses the process that claimed node {node.id}; another "
            + f"session or a human (milknado graph accept {node.id}) must decide"
        )


def _already_applied(node: MikadoNode, latest: AttemptReview | None, new: AttemptReview) -> bool:
    """Report a repeated decision; refuse to overturn an acceptance."""
    if latest is None or latest.attempt_id != new.attempt_id:
        return False
    if latest.verdict == REJECT:
        return new.verdict == REJECT and node.status is not NodeStatus.DONE
    if node.status is NodeStatus.DONE and new.verdict == REJECT:
        raise ValueError(f"node {node.id} is already accepted by {latest.reviewer}")
    return node.status is NodeStatus.DONE


def _reopen(pipeline: StatusPipeline, conn: sqlite3.Connection, node: MikadoNode) -> None:
    """Return a rejected node to pending, so that its worker slot is free for the rework."""
    if node.archived_at is not None:
        raise ValueError(f"Node {node.id} is archived; unarchive it first.")

    def mutate() -> bool:
        _ = conn.execute(
            "UPDATE nodes SET status = 'pending', completed_at = NULL, worktree_path = NULL, "
            + "branch_name = NULL, run_id = NULL, pid = NULL WHERE id = ?",
            (node.id,),
        )
        _ = conn.execute(
            "UPDATE execution_group_tasks SET status = NULL, result = NULL WHERE node_id = ?",
            (node.id,),
        )
        return True

    _ = pipeline.run(
        lambda nid: _reads.get_node(conn, nid),
        node.id,
        NodeStatus.DONE,
        NodeStatus.PENDING,
        mutate,
    )


def decide_attempt(
    pipeline: StatusPipeline, conn: sqlite3.Connection, node_id: int, review: AttemptReview
) -> None:
    """Record one decision about a finished attempt; a rejection reopens the same node."""
    _ = conn.execute("BEGIN IMMEDIATE")
    with conn:
        node = _reads.get_node(conn, node_id)
        if node is None:
            raise ValueError(f"node {node_id} not found")
        if _already_applied(node, latest_review(conn, node_id), review):
            return
        if node.status is not NodeStatus.DONE or node.run_id != review.attempt_id:
            raise ValueError(
                f"{review.attempt_id or 'a manual close'} is not the finished attempt of node "
                + f"{node_id} (status {node.status.value}, attempt {node.run_id or 'none'})"
            )
        _assert_independent(conn, node, review.reviewer)
        _ = append_review(conn, node_id, review, datetime.now(UTC).isoformat())
        if review.verdict == REJECT:
            _reopen(pipeline, conn, node)
