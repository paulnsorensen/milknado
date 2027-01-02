"""Evidence rows: references tied to the attempt whose result they support."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import cast

from milknado.domains.common.evidence import EvidenceRef
from milknado.domains.common.readiness import AttemptEvidence
from milknado.domains.graph._prerequisite_sql import satisfied
from milknado.domains.graph._run_persistence import deposit_run_message
from milknado.domains.graph._sqlite_rows import as_tuple, fetchall, fetchone

# attempt_id is the value that node_reviews.attempt_id judges.
MIGRATIONS = (
    (
        70,
        "CREATE TABLE IF NOT EXISTS attempt_evidence (attempt_id TEXT NOT NULL, "
        + "node_id INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE, "
        + "kind TEXT NOT NULL, ref TEXT NOT NULL, recorded_at TEXT NOT NULL, "
        + "PRIMARY KEY (attempt_id, kind, ref))",
    ),
)


def _owned_attempt(conn: sqlite3.Connection, run_id: str) -> tuple[int, str]:
    """Return the node and attempt that the run works for; refuse a run that lost the node.

    A runner worker has its own run ID. It deposits for the run that owns the node.
    """
    row = fetchone(
        conn,
        "SELECT r.node_id, n.run_id, n.run_id = r.run_id OR (r.status = 'running' "
        + "AND n.status = 'running' AND EXISTS (SELECT 1 FROM task_attempts a "
        + "WHERE a.attempt_id = r.attempt_id AND a.outcome = 'active' "
        + "AND a.owner_run_id = n.run_id)) "
        + "FROM runs r JOIN nodes n ON n.id = r.node_id WHERE r.run_id = ?",
        (run_id,),
    )
    if row is None:
        raise ValueError(f"run {run_id!r} not found")
    node_id, attempt_id, owns = as_tuple(row)
    if owns != 1:
        raise ValueError(f"run {run_id!r} no longer owns node {node_id}; deposit refused")
    return cast(int, node_id), cast(str, attempt_id)


def deposit_result(
    conn: sqlite3.Connection, run_id: str, payload: str, evidence: Sequence[EvidenceRef]
) -> int:
    """Store a result and its references in one transaction; return the message sequence."""
    now = datetime.now(UTC).isoformat()
    _ = conn.execute("BEGIN IMMEDIATE")
    with conn:
        node_id, attempt_id = _owned_attempt(conn, run_id)
        accepted = f"SELECT 1 FROM nodes n WHERE n.id = ? AND {satisfied('n')}"
        if evidence and fetchone(conn, accepted, (node_id,)) is not None:
            raise ValueError(f"attempt {attempt_id} is already accepted; its evidence is final")
        _ = conn.executemany(
            "INSERT OR IGNORE INTO attempt_evidence VALUES (?, ?, ?, ?, ?)",
            [(attempt_id, node_id, item.kind, item.ref, now) for item in evidence],
        )
        return deposit_run_message(conn, run_id, "result", payload, now)


def evidence_for(conn: sqlite3.Connection, node_id: int) -> tuple[AttemptEvidence, ...]:
    """Return the references of the node's attempt and of its accepted prerequisites."""
    rows = fetchall(
        conn,
        "SELECT e.node_id, e.attempt_id, e.kind, e.ref FROM attempt_evidence e "
        + "JOIN nodes n ON n.id = e.node_id AND n.run_id = e.attempt_id WHERE n.id = ? "
        + "OR (n.id IN (SELECT child_id FROM edges WHERE parent_id = ?) "
        + f"AND {satisfied('n')}) ORDER BY e.node_id, e.rowid",
        (node_id, node_id),
    )
    return tuple(
        AttemptEvidence(
            cast(int, values[0]), cast(str, values[1]), cast(str, values[2]), cast(str, values[3])
        )
        for values in (as_tuple(row) for row in rows)
    )
