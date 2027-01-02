"""The shared blocker check: what holds a node back, and what to run next."""

from __future__ import annotations

import sqlite3
from typing import cast

import milknado.domains.graph._goal_review as _goal_review
import milknado.domains.graph._reads as _reads
from milknado.domains.common import MikadoNode, NodeKind, NodeStatus
from milknado.domains.common.errors import PrerequisitesIncomplete
from milknado.domains.common.readiness import Blocker, NodeReadiness
from milknado.domains.graph._dispatch_readiness import ready_node_ids
from milknado.domains.graph._prerequisite_sql import has_open_prerequisite, satisfied
from milknado.domains.graph._sqlite_rows import fetchall, fetchone

_BlockerMap = dict[int, tuple[Blocker, ...]]


def _next_command(node_id: int, kind: str, status: str, waits: bool) -> str:
    """Name the command that moves one open node forward."""
    if waits or status == NodeStatus.RUNNING.value:
        return f"milknado graph explain {node_id}"
    if kind == NodeKind.TASK.value:
        return f"milknado_todo_claim(node_id={node_id})"
    return f'milknado_todo_set_status(node_id={node_id}, status="done")'


def _open_prerequisites(conn: sqlite3.Connection, node_id: int | None = None) -> _BlockerMap:
    """Map each waiting node to its open prerequisites, for one node or the whole graph."""
    scope, params = ("", ()) if node_id is None else (" AND e.parent_id = ?", (node_id,))
    rows = fetchall(
        conn,
        "SELECT e.parent_id, c.id, c.description, c.status, c.kind, "
        + has_open_prerequisite("c.id")
        + " FROM edges e JOIN nodes c ON c.id = e.child_id "
        + f"WHERE NOT ({satisfied('c')}){scope} ORDER BY e.parent_id, c.id",
        params,
    )
    found: dict[int, list[Blocker]] = {}
    for row in rows:
        blocker_id, status = cast(int, row[1]), cast(str, row[3])
        waits = cast(int, row[5]) == 1
        command = _next_command(blocker_id, cast(str, row[4]), status, waits)
        found.setdefault(cast(int, row[0]), []).append(
            Blocker(blocker_id, cast(str, row[2]), status, command)
        )
    return {waiting: tuple(blockers) for waiting, blockers in found.items()}


def open_prerequisites(conn: sqlite3.Connection, node_id: int) -> tuple[Blocker, ...]:
    """Return the prerequisites that still block ``node_id``."""
    return _open_prerequisites(conn, node_id).get(node_id, ())


def assert_unblocked(conn: sqlite3.Connection, node_id: int) -> None:
    """Refuse to start or close a node while a prerequisite is open."""
    if blockers := open_prerequisites(conn, node_id):
        raise PrerequisitesIncomplete(node_id, blockers)


def _own_reason(conn: sqlite3.Connection, node: MikadoNode) -> tuple[str, str] | None:
    """Return why the node's own state keeps it from being ready, and the next command."""
    explain = f"milknado graph explain {node.id}"
    if node.archived_at is not None:
        return "archived", f"milknado graph unarchive {node.id}"
    if node.status is NodeStatus.DONE:
        return "already done", "milknado graph explain"
    if node.status is NodeStatus.RUNNING:
        return f"already running as {node.run_id or 'an unnamed run'}", explain
    admission = _goal_review.goal_admission(conn, node.id)
    if not admission.allowed:
        review = admission.review_id
        return f"paused by goal review {review}", f"milknado graph review {review} accepted"
    return None


def _shape_reason(conn: sqlite3.Connection, node: MikadoNode) -> tuple[str, str]:
    """Explain an unblocked node that the ready query still leaves out."""
    command = _next_command(node.id, node.kind.value, node.status.value, waits=False)
    if node.status is not NodeStatus.PENDING:
        return f"{node.status.value}; claim it to retry", command
    has_child = fetchone(conn, "SELECT 1 FROM nodes WHERE parent_id = ? LIMIT 1", (node.id,))
    if node.kind is NodeKind.GOAL and has_child is None:
        return "goal has no child nodes yet", f"milknado_todo_add(parent_id={node.id}, ...)"
    return "top-level node: nothing depends on it", command


def _explain(
    conn: sqlite3.Connection, node: MikadoNode, ready: bool, blockers: tuple[Blocker, ...]
) -> NodeReadiness:
    if ready:
        command = _next_command(node.id, node.kind.value, node.status.value, waits=False)
        reason = "ready"
    elif own := _own_reason(conn, node):
        reason, command = own
    elif blockers:
        count = len(blockers)
        reason = f"waits for {count} prerequisite{'s' if count > 1 else ''}"
        command = blockers[0].next_command
    else:
        reason, command = _shape_reason(conn, node)
    dependents = fetchall(
        conn, "SELECT parent_id FROM edges WHERE child_id = ? ORDER BY parent_id", (node.id,)
    )
    unblocks = tuple(cast(int, row[0]) for row in dependents)
    status = node.status.value
    return NodeReadiness(
        node.id, node.description, status, ready, reason, command, blockers, unblocks
    )


def explain_readiness(
    conn: sqlite3.Connection, node_id: int | None = None
) -> tuple[NodeReadiness, ...]:
    """Explain one node, or every open node with the ready ones first."""
    if node_id is None:
        nodes = [n for n in _reads.get_all_nodes(conn) if n.status is not NodeStatus.DONE]
    elif (node := _reads.get_node(conn, node_id)) is not None:
        nodes = [node]
    else:
        raise ValueError(f"node {node_id} not found")
    ready, blocked = set(ready_node_ids(conn)), _open_prerequisites(conn, node_id)
    return tuple(
        _explain(conn, node, node.id in ready, blocked.get(node.id, ()))
        for node in sorted(nodes, key=lambda node: (node.id not in ready, node.id))
    )
