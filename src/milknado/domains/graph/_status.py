"""Status-transition free functions for MikadoGraph, driven by StatusPipeline.

Each function wraps the corresponding _transitions.* call (SQL unchanged) in
a pipeline.run(...) so registered StatusMiddleware fire before/after the
write, in the original log-then-notify order.
"""

from __future__ import annotations

import logging
import sqlite3

import milknado.domains.graph._goal_review as _goal_review
import milknado.domains.graph._owner_release as _owner_release
import milknado.domains.graph._reads as _reads
import milknado.domains.graph._transitions as _transitions
from milknado.domains.common import MikadoNode, NodeStatus
from milknado.domains.graph._blockers import (
    NONE_CLOSING,
    assert_unblocked,
    open_prerequisites,
)
from milknado.domains.graph._node_claims import assert_holder
from milknado.domains.graph._pipeline import StatusPipeline
from milknado.domains.graph._sqlite_rows import as_tuple as _values
from milknado.domains.graph._sqlite_rows import fetchone
from milknado.domains.graph._task_attempts import reset_failed_attempts
from milknado.domains.graph._verification import validate_done_verification
from milknado.domains.graph.status_flow import (
    subtree_post_order,
    todo_status_steps,
    validate_todo_status,
)

_logger = logging.getLogger(__name__)


def _reject_archived(conn: sqlite3.Connection, node_id: int) -> None:
    """Refuse status writes on an archived node (shelved work is immutable)."""
    row = fetchone(conn, "SELECT archived_at FROM nodes WHERE id = ?", (node_id,))
    if row is not None and _values(row)[0] is not None:
        raise ValueError(f"Node {node_id} is archived; unarchive it first.")


def _assert_execution_admitted(
    conn: sqlite3.Connection, node: MikadoNode, target: NodeStatus
) -> None:
    if NodeStatus.RUNNING in todo_status_steps(node.status, target):
        _goal_review.assert_admitted(conn, node.id)


def _apply_subtree_status(
    pipeline: StatusPipeline,
    conn: sqlite3.Connection,
    node: MikadoNode,
    target: NodeStatus,
    closing: frozenset[int] = NONE_CLOSING,
) -> bool:
    if node.status == target:
        return False
    for step in todo_status_steps(node.status, target):
        if step is NodeStatus.PENDING:
            reset_failed_attempts(conn, node.id)
            mark_pending(pipeline, conn, node.id)
        else:
            transition_status(pipeline, conn, node.id, step, closing)
    return True


def transition_status(
    pipeline: StatusPipeline,
    conn: sqlite3.Connection,
    node_id: int,
    target: NodeStatus,
    closing: frozenset[int] = NONE_CLOSING,
) -> None:
    if target is NodeStatus.RUNNING:
        _goal_review.assert_admitted(conn, node_id)
    _reject_archived(conn, node_id)
    if target in (NodeStatus.RUNNING, NodeStatus.DONE):
        assert_unblocked(conn, node_id, closing)
    old = _reads.node_status(conn, node_id)

    def mutate() -> bool:
        if target is NodeStatus.RUNNING:
            _transitions.mark_running(conn, node_id)
        else:
            _transitions.transition_status(conn, node_id, target)
        return True

    _ = pipeline.run(lambda nid: _reads.get_node(conn, nid), node_id, old, target, mutate)


def mark_done(pipeline: StatusPipeline, conn: sqlite3.Connection, node_id: int) -> None:
    transition_status(pipeline, conn, node_id, NodeStatus.DONE)


def mark_failed(pipeline: StatusPipeline, conn: sqlite3.Connection, node_id: int) -> None:
    _reject_archived(conn, node_id)
    old = _reads.node_status(conn, node_id)

    def mutate() -> bool:
        _transitions.mark_failed(conn, node_id)
        return True

    _ = pipeline.run(
        lambda nid: _reads.get_node(conn, nid), node_id, old, NodeStatus.FAILED, mutate
    )


def mark_running(
    pipeline: StatusPipeline,
    conn: sqlite3.Connection,
    node_id: int,
    worktree_path: str | None = None,
    branch_name: str | None = None,
    run_id: str | None = None,
) -> None:
    _goal_review.assert_admitted(conn, node_id)
    _reject_archived(conn, node_id)
    assert_unblocked(conn, node_id)
    old = _reads.node_status(conn, node_id)

    def mutate() -> bool:
        _transitions.mark_running(conn, node_id, worktree_path, branch_name, run_id)
        return True

    _ = pipeline.run(
        lambda nid: _reads.get_node(conn, nid), node_id, old, NodeStatus.RUNNING, mutate
    )


def mark_pending(pipeline: StatusPipeline, conn: sqlite3.Connection, node_id: int) -> None:
    _reject_archived(conn, node_id)
    old = _reads.node_status(conn, node_id)

    def mutate() -> bool:
        _transitions.mark_pending(conn, node_id)
        return True

    _ = pipeline.run(
        lambda nid: _reads.get_node(conn, nid), node_id, old, NodeStatus.PENDING, mutate
    )


def mark_blocked(pipeline: StatusPipeline, conn: sqlite3.Connection, node_id: int) -> None:
    transition_status(pipeline, conn, node_id, NodeStatus.BLOCKED)


def set_todo_status(
    pipeline: StatusPipeline,
    conn: sqlite3.Connection,
    node_id: int,
    target: NodeStatus,
    run_id: str = "",
) -> bool:
    """Validate the holder, verification, and transition before applying one facade request."""
    _ = conn.execute("BEGIN IMMEDIATE")
    with conn:
        node = _reads.get_node(conn, node_id)
        if node is None:
            raise ValueError(f"Node {node_id} not found")
        _reject_archived(conn, node_id)
        assert_holder(conn, [node], run_id)
        if target is NodeStatus.DONE:
            validate_done_verification(conn, node_id, [node])
        validate_todo_status(node, target)
        _assert_execution_admitted(conn, node, target)
        return _apply_subtree_status(pipeline, conn, node, target)


def set_subtree_status(
    pipeline: StatusPipeline, conn: sqlite3.Connection, root_id: int, target: NodeStatus
) -> int:
    """Validate once, then atomically update each live subtree node children-first.

    Nodes that this call closes do not block each other: the caller reports them finished
    together. A node that was already done still needs its acceptance first.
    """
    _ = conn.execute("BEGIN IMMEDIATE")
    with conn:
        root = _reads.get_node(conn, root_id)
        if root is None:
            raise ValueError(f"Node {root_id} not found")
        ordered = subtree_post_order(
            _reads.get_children_map(conn, include_archived=True),
            root,
        )
        live = [node for node in ordered if node.archived_at is None]
        closing = NONE_CLOSING
        assert_holder(conn, [n for n in live if n.status is not target], "")
        if target is NodeStatus.DONE:
            validate_done_verification(conn, root_id, live)
            closing = frozenset(n.id for n in live if n.status is not NodeStatus.DONE)
        for node in live:
            validate_todo_status(node, target)
            _assert_execution_admitted(conn, node, target)
        return sum(_apply_subtree_status(pipeline, conn, node, target, closing) for node in live)


def reconcile_completed_goals(pipeline: StatusPipeline, conn: sqlite3.Connection) -> int:
    """Mark pending goals DONE when every direct child is done and accepted.

    One pass is enough: a goal that closes here still waits for its own acceptance
    before it can satisfy its parent.
    """
    eligible = [
        node
        for node in _reads.get_all_nodes(conn)
        if node.kind.value == "goal"
        and node.status is NodeStatus.PENDING
        and _reads.get_children(conn, node.id)
        and not open_prerequisites(conn, node.id)
    ]
    return sum(set_subtree_status(pipeline, conn, goal.id, NodeStatus.DONE) for goal in eligible)


def complete_root(pipeline: StatusPipeline, conn: sqlite3.Connection) -> bool:
    """Auto-complete root when all non-root nodes are done.

    Returns True if root was completed.
    """
    _ = conn.execute("BEGIN IMMEDIATE")
    with conn:
        root = _reads.get_root(conn)
        if root is None or root.status != NodeStatus.PENDING:
            return False
        others = [n for n in _reads.get_all_nodes(conn) if n.id != root.id]
        unfinished = any(n.status is not NodeStatus.DONE for n in others)
        if not others or unfinished or open_prerequisites(conn, root.id):
            return False
        _goal_review.assert_admitted(conn, root.id)
        mark_running(pipeline, conn, root.id)
        mark_done(pipeline, conn, root.id)
        return True


def claim_node(
    pipeline: StatusPipeline,
    conn: sqlite3.Connection,
    node_id: int,
    run_id: str,
    *,
    now: str,
    concurrency_limit: int,
    pid: int | None = None,
    group_reservation: bool = False,
) -> bool:
    """Atomically claim a claimable node, including its dispatch PID fence."""
    old = _reads.node_status(conn, node_id)

    def mutate() -> bool:
        return _transitions.claim_node(
            conn,
            node_id,
            run_id,
            now,
            concurrency_limit,
            pid=pid,
            group_reservation=group_reservation,
        )

    return pipeline.run(
        lambda nid: _reads.get_node(conn, nid), node_id, old, NodeStatus.RUNNING, mutate
    )


def release(pipeline: StatusPipeline, conn: sqlite3.Connection, node_id: int, run_id: str) -> bool:
    """Release a RUNNING claim back to PENDING, fenced on the run_id.

    Used by dispatch cleanup to undo a claim whose startup failed, without
    clobbering a node already re-claimed under a different run. Fenced on both
    run_id and status = 'running' (see _owner_release.release), so a node that
    completed DONE between the caller's read and this write is never walked
    back to PENDING. Returns whether the release landed.
    """

    def mutate() -> bool:
        return _owner_release.release(conn, node_id, run_id)

    return pipeline.run(
        lambda nid: _reads.get_node(conn, nid),
        node_id,
        NodeStatus.RUNNING,
        NodeStatus.PENDING,
        mutate,
    )


def mark_terminal(
    pipeline: StatusPipeline,
    conn: sqlite3.Connection,
    node_id: int,
    run_id: str,
    status: NodeStatus,
    *,
    preserve_recovery: bool = False,
) -> bool:
    """Write a terminal status (DONE/FAILED) gated on the run_id fence.

    A prerequisite can appear while the run works. The finished node then becomes
    BLOCKED instead of DONE, so nothing builds on it before the prerequisite is met.
    """

    def mutate() -> bool:
        return _transitions.mark_terminal(
            conn, node_id, run_id, status, preserve_recovery=preserve_recovery
        )

    wrote = pipeline.run(
        lambda nid: _reads.get_node(conn, nid), node_id, NodeStatus.RUNNING, status, mutate
    )
    if wrote or status is not NodeStatus.DONE:
        return wrote
    if not (blockers := open_prerequisites(conn, node_id)):
        return False
    _logger.warning(
        "node %d finished behind open prerequisites %s; blocked instead of done",
        node_id,
        [blocker.node_id for blocker in blockers],
    )
    return mark_blocked_fenced(pipeline, conn, node_id, run_id)


def mark_blocked_fenced(
    pipeline: StatusPipeline,
    conn: sqlite3.Connection,
    node_id: int,
    run_id: str,
) -> bool:
    """Fence a running node into BLOCKED while retaining its pinned worktree."""
    return pipeline.run(
        lambda nid: _reads.get_node(conn, nid),
        node_id,
        NodeStatus.RUNNING,
        NodeStatus.BLOCKED,
        lambda: _transitions.mark_blocked(conn, node_id, run_id),
    )
