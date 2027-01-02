"""Structural node mutations for MikadoGraph."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from typing import cast

from milknado.domains.common import BUILTIN_FLAVORS, VALID_CHILD_KINDS, NodeKind, NodeStatus
from milknado.domains.common.errors import ArchiveIneligible, InvalidContainment
from milknado.domains.graph._persistence import children_id_map, set_file_ownership
from milknado.domains.graph._sqlite_rows import fetchall, fetchone


def _values(row: sqlite3.Row) -> tuple[object, ...]:
    return cast(tuple[object, ...], cast(object, row))


def _collect_subtree_post_order(children_map: dict[int, list[int]], node_id: int) -> list[int]:
    """Subtree ids in post-order (children before parents), each visited once.

    Dedups shared descendants reachable via diamond wiring so a delete pass
    touches every node exactly once and never re-visits an already-removed id.
    """
    visited: set[int] = {node_id}
    ordered: list[int] = []
    stack: list[tuple[int, bool]] = [(node_id, False)]
    while stack:
        current, expanded = stack.pop()
        if expanded:
            ordered.append(current)
            continue
        stack.append((current, True))
        for child in reversed(children_map.get(current, [])):
            if child not in visited:
                visited.add(child)
                stack.append((child, False))
    return ordered


def _delete_one(conn: sqlite3.Connection, node_id: int) -> None:
    if fetchone(conn, "SELECT 1 FROM execution_groups WHERE active_node_id = ?", (node_id,)):
        raise ValueError(f"Node {node_id} has an active execution group")
    _ = conn.execute("DELETE FROM execution_group_tasks WHERE node_id = ?", (node_id,))
    _ = conn.execute("DELETE FROM edges WHERE parent_id = ? OR child_id = ?", (node_id, node_id))
    _ = conn.execute("DELETE FROM goal_claims WHERE goal_id = ?", (node_id,))
    _ = conn.execute("DELETE FROM file_ownership WHERE node_id = ?", (node_id,))
    _ = conn.execute(
        "DELETE FROM run_messages WHERE run_id IN (SELECT run_id FROM runs WHERE node_id = ?)",
        (node_id,),
    )
    _ = conn.execute("DELETE FROM node_reviews WHERE node_id = ?", (node_id,))
    _ = conn.execute("DELETE FROM runs WHERE node_id = ?", (node_id,))
    _ = conn.execute("UPDATE nodes SET parent_id = NULL WHERE parent_id = ?", (node_id,))
    _ = conn.execute("DELETE FROM nodes WHERE id = ?", (node_id,))


def delete_subtree(conn: sqlite3.Connection, node_id: int, cascade: bool) -> int:
    """Delete a node, optionally including its whole subtree, atomically."""
    if fetchone(conn, "SELECT 1 FROM nodes WHERE id = ?", (node_id,)) is None:
        raise ValueError(f"Node {node_id} not found")
    has_children = (
        fetchone(conn, "SELECT 1 FROM edges WHERE parent_id = ? LIMIT 1", (node_id,)) is not None
    )
    if has_children and not cascade:
        raise ValueError(f"Node {node_id} has children; pass cascade=True to delete subtree")
    if not has_children:
        with conn:
            _delete_one(conn, node_id)
        return 1
    ordered = _collect_subtree_post_order(children_id_map(conn), node_id)
    with conn:
        for nid in ordered:
            _delete_one(conn, nid)
    return len(ordered)


def archive_subtree(conn: sqlite3.Connection, node_id: int, *, now: str | None = None) -> int:
    """Atomically validate and archive an all-DONE canonical subtree."""
    _ = conn.execute("BEGIN IMMEDIATE")
    try:
        if fetchone(conn, "SELECT 1 FROM nodes WHERE id = ?", (node_id,)) is None:
            raise ValueError(f"Node {node_id} not found")
        rows = fetchall(
            conn,
            """
            WITH RECURSIVE subtree(id) AS (
                SELECT ?
                UNION
                SELECT e.child_id FROM edges e JOIN subtree s ON e.parent_id = s.id
            )
            SELECT n.id, n.status FROM nodes n JOIN subtree s ON s.id = n.id
            """,
            (node_id,),
        )
        non_done = sorted(
            cast(int, values[0])
            for values in (_values(row) for row in rows)
            if cast(str, values[1]) != NodeStatus.DONE.value
        )
        if non_done:
            raise ArchiveIneligible(tuple(non_done))
        stamp = now or datetime.now(UTC).isoformat()
        _ = conn.execute(
            """
            WITH RECURSIVE subtree(id) AS (
                SELECT ?
                UNION
                SELECT e.child_id FROM edges e JOIN subtree s ON e.parent_id = s.id
            )
            UPDATE nodes SET archived_at = ? WHERE id IN (SELECT id FROM subtree)
            """,
            (node_id, stamp),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return len(rows)


def _external_archived_ancestor(conn: sqlite3.Connection, node_id: int) -> int | None:
    row = fetchone(
        conn,
        """
        WITH RECURSIVE subtree(id) AS (
            SELECT ?
            UNION
            SELECT e.child_id FROM edges e JOIN subtree s ON e.parent_id = s.id
        ),
        ancestors(id) AS (
            SELECT e.parent_id FROM edges e JOIN subtree s ON e.child_id = s.id
            UNION
            SELECT e.parent_id FROM edges e JOIN ancestors a ON e.child_id = a.id
        )
        SELECT MIN(a.id)
        FROM ancestors a
        JOIN nodes n ON n.id = a.id
        WHERE n.archived_at IS NOT NULL
          AND a.id NOT IN (SELECT id FROM subtree)
        """,
        (node_id,),
    )
    return cast(int | None, _values(row)[0]) if row else None


def _archived_subtree_ids(conn: sqlite3.Connection, node_id: int) -> list[int]:
    rows = fetchall(
        conn,
        """
        WITH RECURSIVE subtree(id) AS (
            SELECT ?
            UNION
            SELECT e.child_id FROM edges e JOIN subtree s ON e.parent_id = s.id
        )
        SELECT n.id FROM nodes n JOIN subtree s ON s.id = n.id
        WHERE n.archived_at IS NOT NULL
        """,
        (node_id,),
    )
    return [cast(int, _values(row)[0]) for row in rows]


def unarchive_subtree(conn: sqlite3.Connection, node_id: int) -> int:
    """Atomically restore a subtree unless an external archived ancestor remains."""
    _ = conn.execute("BEGIN IMMEDIATE")
    try:
        if fetchone(conn, "SELECT 1 FROM nodes WHERE id = ?", (node_id,)) is None:
            raise ValueError(f"Node {node_id} not found")
        ancestor = _external_archived_ancestor(conn, node_id)
        if ancestor is not None:
            raise ValueError(
                f"Cannot unarchive {node_id} under archived ancestor {ancestor}; "
                + "unarchive the ancestor first."
            )
        archived = _archived_subtree_ids(conn, node_id)
        _ = conn.executemany(
            "UPDATE nodes SET archived_at = NULL WHERE id = ?",
            [(nid,) for nid in archived],
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return len(archived)


def _validate_kind_change_containment(
    conn: sqlite3.Connection, node_id: int, new_kind: NodeKind
) -> None:
    parent = fetchone(
        conn,
        "SELECT n.kind FROM edges e JOIN nodes n ON n.id = e.parent_id WHERE e.child_id = ?",
        (node_id,),
    )
    if parent is not None:
        parent_kind = NodeKind(cast(str, _values(parent)[0]))
        if new_kind not in VALID_CHILD_KINDS.get(parent_kind, set()):
            raise InvalidContainment(parent_kind, new_kind)
    children = fetchall(
        conn,
        "SELECT n.kind FROM edges e JOIN nodes n ON n.id = e.child_id WHERE e.parent_id = ?",
        (node_id,),
    )
    for child in children:
        child_kind = NodeKind(cast(str, _values(child)[0]))
        if child_kind not in VALID_CHILD_KINDS.get(new_kind, set()):
            raise InvalidContainment(new_kind, child_kind)


def update_node_fields(
    conn: sqlite3.Connection,
    node_id: int,
    description: str | None,
    kind: NodeKind | None,
    flavor: str | None = None,
    artifact_path: str | None = None,
    flavor_registry: frozenset[str] = BUILTIN_FLAVORS,
    *,
    _in_transaction: bool = False,
) -> None:
    """Update description, kind, flavor, and/or artifact_path; raise if node absent."""
    if flavor is not None and flavor not in flavor_registry:
        raise ValueError(f"unknown flavor {flavor!r}; valid flavors: {sorted(flavor_registry)}")
    fields: list[str] = []
    values: list[object] = []
    if description is not None:
        fields.append("description = ?")
        values.append(description)
    if kind is not None:
        _validate_kind_change_containment(conn, node_id, kind)
        fields.append("kind = ?")
        values.append(kind.value)
        if kind != NodeKind.TASK:
            if flavor is not None:
                raise ValueError(
                    "flavor is only valid for task nodes; cannot set flavor with non-task kind"
                )
            fields.append("flavor = ?")
            values.append(None)
    elif flavor is not None:
        row = fetchone(conn, "SELECT kind FROM nodes WHERE id = ?", (node_id,))
        if row is None:
            raise ValueError(f"Node {node_id} not found")
        existing_kind = NodeKind(cast(str, _values(row)[0]))
        if existing_kind != NodeKind.TASK:
            raise ValueError(
                "flavor is only valid for task nodes; "
                + f"node {node_id} has kind {existing_kind.value!r}"
            )
    if flavor is not None:
        fields.append("flavor = ?")
        values.append(flavor)
    if artifact_path is not None:
        fields.append("artifact_path = ?")
        values.append(artifact_path)
    if not fields:
        raise ValueError("nothing to update")
    values.append(node_id)
    cur = conn.execute(f"UPDATE nodes SET {', '.join(fields)} WHERE id = ?", values)
    if cur.rowcount == 0:
        raise ValueError(f"Node {node_id} not found")
    if not _in_transaction:
        conn.commit()


def edit_node(
    conn: sqlite3.Connection,
    node_id: int,
    description: str | None,
    kind: NodeKind | None,
    flavor: str | None,
    artifact_path: str | None,
    files: tuple[str, ...] | None,
    flavor_registry: frozenset[str] = BUILTIN_FLAVORS,
) -> None:
    """Atomically update node fields and file ownership; raise if node absent."""
    has_fields = any(value is not None for value in (description, kind, flavor, artifact_path))
    if not has_fields and files is None:
        raise ValueError("nothing to edit")
    _ = conn.execute("BEGIN IMMEDIATE")
    with conn:
        if fetchone(conn, "SELECT 1 FROM nodes WHERE id = ?", (node_id,)) is None:
            raise ValueError(f"Node {node_id} not found")
        if has_fields:
            update_node_fields(
                conn,
                node_id,
                description,
                kind,
                flavor,
                artifact_path,
                flavor_registry,
                _in_transaction=True,
            )
        if files is not None:
            set_file_ownership(conn, node_id, list(files), _in_transaction=True)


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
        stack.extend(cast(int, _values(row)[0]) for row in rows)
    return False


def reparent(conn: sqlite3.Connection, node_id: int, new_parent_id: int | None) -> None:
    """Atomically move a node, refusing missing, archived, illegal, or cyclic parents."""
    _ = conn.execute("BEGIN IMMEDIATE")
    try:
        node_row = fetchone(conn, "SELECT kind FROM nodes WHERE id = ?", (node_id,))
        if node_row is None:
            raise ValueError(f"Node {node_id} not found")
        if new_parent_id is not None:
            parent_row = fetchone(
                conn, "SELECT kind, archived_at FROM nodes WHERE id = ?", (new_parent_id,)
            )
            if parent_row is None:
                raise ValueError(f"new_parent_id {new_parent_id} not found")
            parent_values = _values(parent_row)
            if parent_values[1] is not None:
                raise ValueError(
                    f"Cannot add a node under archived parent {new_parent_id}; unarchive it first."
                )
            node_kind = NodeKind(cast(str, _values(node_row)[0]))
            parent_kind = NodeKind(cast(str, parent_values[0]))
            if node_kind not in VALID_CHILD_KINDS.get(parent_kind, set()):
                raise InvalidContainment(parent_kind, node_kind)
            if new_parent_id == node_id or would_create_cycle(conn, new_parent_id, node_id):
                raise ValueError(
                    f"re-parenting {node_id} under {new_parent_id} would create a cycle"
                )
        _ = conn.execute(
            "DELETE FROM edges WHERE child_id = ? "
            + "AND parent_id = (SELECT parent_id FROM nodes WHERE id = ?)",
            (node_id, node_id),
        )
        if new_parent_id is not None:
            # The new parent can already depend on this node through a prerequisite edge.
            _ = conn.execute(
                "INSERT OR IGNORE INTO edges (parent_id, child_id) VALUES (?, ?)",
                (new_parent_id, node_id),
            )
        _ = conn.execute("UPDATE nodes SET parent_id = ? WHERE id = ?", (new_parent_id, node_id))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
