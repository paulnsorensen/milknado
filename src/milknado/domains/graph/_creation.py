"""Node and edge persistence free functions for MikadoGraph.

Inline transaction logic extracted from graph.py, mirroring the
_persistence.py / _mutations.py / _transitions.py free-function convention.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import cast

from milknado.domains.common import (
    VALID_CHILD_KINDS,
    MikadoEdge,
    MikadoNode,
    NodeKind,
    NodeSpec,
    NodeStatus,
)
from milknado.domains.common.errors import InvalidContainment
from milknado.domains.common.types import DEFAULT_FLAVOR
from milknado.domains.graph._persistence import row_to_node
from milknado.domains.graph._reads import get_node
from milknado.domains.graph._sqlite_rows import as_tuple, fetchall, fetchone

_logger = logging.getLogger(__name__)


@contextmanager
def _transaction_owner(conn: sqlite3.Connection) -> Generator[None]:
    owns_transaction = not conn.in_transaction
    if owns_transaction:
        _ = conn.execute("BEGIN IMMEDIATE")
    try:
        yield
    except Exception:
        if owns_transaction:
            conn.rollback()
        raise
    if owns_transaction:
        conn.commit()


def _get_active_parent(conn: sqlite3.Connection, parent_id: int) -> MikadoNode:
    parent = get_node(conn, parent_id)
    if parent is None:
        raise ValueError(f"parent_id {parent_id} not found")
    if parent.archived_at is not None:
        raise ValueError(
            f"Cannot add a node under archived parent {parent_id}; unarchive it first."
        )
    return parent


def validate_parent(conn: sqlite3.Connection, parent_id: int | None, kind: NodeKind) -> None:
    if parent_id is None:
        return
    parent = _get_active_parent(conn, parent_id)
    if kind not in VALID_CHILD_KINDS.get(parent.kind, set()):
        raise InvalidContainment(parent.kind, kind)


def validate_prereqs(
    conn: sqlite3.Connection, prereqs: Sequence[int], parent_id: int | None
) -> None:
    if len(prereqs) != len(set(prereqs)):
        raise ValueError("prereqs contains duplicate node ids")
    for prereq_id in prereqs:
        if get_node(conn, prereq_id) is None:
            raise ValueError(f"prereq {prereq_id} not found")
        if prereq_id == parent_id:
            raise ValueError(f"prereq {prereq_id} duplicates parent_id {parent_id}")


def validate_flavor(
    kind: NodeKind, flavor: str | None, flavor_registry: frozenset[str]
) -> str | None:
    # flavor validation: TASK defaults to IMPLEMENT, non-TASK must be None
    if kind != NodeKind.TASK and flavor is not None:
        raise ValueError(f"flavor must be None for kind={kind.value}; got {flavor!r}")
    flavor_value = (flavor or DEFAULT_FLAVOR) if kind == NodeKind.TASK else None
    if flavor_value is not None and flavor_value not in flavor_registry:
        raise ValueError(
            f"unknown flavor {flavor_value!r}; valid flavors: {sorted(flavor_registry)}"
        )
    return flavor_value


def insert_node(
    conn: sqlite3.Connection,
    description: str,
    parent_id: int | None,
    spec: NodeSpec,
    flavor: str | None,
) -> int:
    now = datetime.now(UTC).isoformat()
    cur = conn.execute(
        "INSERT INTO nodes "
        + "(description, status, parent_id, created_at, oversized, batch_index, "
        + "kind, flavor, wiki_ref, github_ref, artifact_path) "
        + "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            description,
            NodeStatus.PENDING.value,
            parent_id,
            now,
            int(spec.oversized),
            spec.batch_index,
            spec.kind.value,
            flavor,
            spec.wiki_ref,
            spec.github_ref,
            spec.artifact_path,
        ),
    )
    if cur.lastrowid is None:
        raise RuntimeError("add_node INSERT did not return lastrowid")
    return cur.lastrowid


def would_create_cycle(conn: sqlite3.Connection, parent_id: int, child_id: int) -> bool:
    """True if edge parent_id->child_id would make child_id its own ancestor.

    Walks ancestors of parent_id; reaching child_id means child_id already sits
    above parent_id, so adding the edge closes a loop.
    """
    visited: set[int] = set()
    stack = [parent_id]
    while stack:
        current = stack.pop()
        if current == child_id:
            return True
        if current in visited:
            continue
        visited.add(current)
        rows = fetchall(conn, "SELECT parent_id FROM edges WHERE child_id = ?", (current,))
        stack.extend(cast(int, as_tuple(row)[0]) for row in rows)
    return False


def add_node(
    conn: sqlite3.Connection,
    description: str,
    parent_id: int | None,
    spec: NodeSpec,
    files: tuple[str, ...] = (),
) -> MikadoNode:
    kind = cast(object, spec.kind)
    if not isinstance(kind, NodeKind):
        raise ValueError(f"invalid kind: {kind!r}")
    with _transaction_owner(conn):
        validate_parent(conn, parent_id, kind)
        validate_prereqs(conn, spec.prereqs, parent_id)
        flavor = validate_flavor(kind, spec.flavor, spec.flavor_registry)
        node_id = insert_node(conn, description, parent_id, spec, flavor)
        if parent_id is not None:
            _ = conn.execute(
                "INSERT INTO edges (parent_id, child_id) VALUES (?, ?)",
                (parent_id, node_id),
            )
        for prereq_id in spec.prereqs:
            if would_create_cycle(conn, node_id, prereq_id):
                raise ValueError(f"Edge {node_id}->{prereq_id} would create a cycle")
        _ = conn.executemany(
            "INSERT INTO edges (parent_id, child_id) VALUES (?, ?)",
            [(node_id, prereq_id) for prereq_id in spec.prereqs],
        )
        _ = conn.executemany(
            "INSERT INTO file_ownership (node_id, file_path) VALUES (?, ?)",
            [(node_id, path) for path in files],
        )
    _logger.debug("node %d created: %r", node_id, description[:80])
    row = fetchone(conn, "SELECT * FROM nodes WHERE id = ?", (node_id,))
    if row is None:
        raise RuntimeError("add_node INSERT did not return a node")
    return row_to_node(row)


def add_edge(conn: sqlite3.Connection, parent_id: int, child_id: int) -> MikadoEdge:
    with _transaction_owner(conn):
        _ = _get_active_parent(conn, parent_id)
        if would_create_cycle(conn, parent_id, child_id):
            raise ValueError(f"Edge {parent_id}->{child_id} would create a cycle")
        _ = conn.execute(
            "INSERT INTO edges (parent_id, child_id) VALUES (?, ?)",
            (parent_id, child_id),
        )
    return MikadoEdge(parent_id=parent_id, child_id=child_id)


def remove_edge(conn: sqlite3.Connection, parent_id: int, child_id: int) -> bool:
    with conn:
        _ = conn.execute("BEGIN IMMEDIATE")
        cursor = conn.execute(
            "DELETE FROM edges WHERE parent_id = ? AND child_id = ?",
            (parent_id, child_id),
        )
    return cursor.rowcount > 0


def set_batch_metadata(
    conn: sqlite3.Connection, node_id: int, oversized: bool, batch_index: int | None
) -> None:
    cur = conn.execute(
        "UPDATE nodes SET oversized = ?, batch_index = ? WHERE id = ?",
        (1 if oversized else 0, batch_index, node_id),
    )
    if cur.rowcount == 0:
        raise ValueError(f"Node {node_id} not found")
    conn.commit()


def set_parent_id(conn: sqlite3.Connection, node_id: int, parent_id: int | None) -> None:
    """Update parent_id without creating an edge (used by batching bridge)."""
    with _transaction_owner(conn):
        if parent_id is not None:
            _ = _get_active_parent(conn, parent_id)
        cur = conn.execute(
            "UPDATE nodes SET parent_id = ? WHERE id = ?",
            (parent_id, node_id),
        )
        if cur.rowcount == 0:
            raise ValueError(f"Node {node_id} not found")
