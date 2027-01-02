"""Leased claim rows, and the checks that only the holder passes."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import cast

from milknado.domains.common import MikadoNode, NodeStatus
from milknado.domains.common.claims import LeaseRequest, NodeClaim
from milknado.domains.graph._sqlite_rows import as_tuple, fetchone

# A row outlives its claim: the request key must keep naming the attempt that it created.
MIGRATIONS = (
    (
        69,
        "CREATE TABLE IF NOT EXISTS node_claims (run_id TEXT PRIMARY KEY, "
        + "node_id INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE, "
        + "owner TEXT NOT NULL, request_key TEXT NOT NULL, lease_seconds INTEGER NOT NULL, "
        + "renewed_at TEXT NOT NULL, UNIQUE (owner, request_key))",
    ),
)

_SELECT = "SELECT run_id, node_id, owner, request_key, lease_seconds, renewed_at FROM node_claims "


def _claim(row: sqlite3.Row | None) -> NodeClaim | None:
    if row is None:
        return None
    values = as_tuple(row)
    lease = LeaseRequest(cast(str, values[2]), cast(str, values[3]), cast(int, values[4]))
    renewed_at = datetime.fromisoformat(cast(str, values[5]))
    return NodeClaim(cast(str, values[0]), cast(int, values[1]), lease, renewed_at)


def claim_of_run(conn: sqlite3.Connection, run_id: str | None) -> NodeClaim | None:
    return _claim(fetchone(conn, _SELECT + "WHERE run_id = ?", (run_id,)))


def claim_of_request(conn: sqlite3.Connection, lease: LeaseRequest) -> NodeClaim | None:
    """Return the claim that an earlier call with the same owner and key created."""
    where = "WHERE owner = ? AND request_key = ?"
    return _claim(fetchone(conn, _SELECT + where, (lease.owner, lease.request_key)))


def save_claim(conn: sqlite3.Connection, claim: NodeClaim) -> None:
    """Insert a claim, or renew the lease of the same attempt."""
    _ = conn.execute(
        "INSERT INTO node_claims VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (run_id) DO UPDATE SET "
        + "lease_seconds = excluded.lease_seconds, renewed_at = excluded.renewed_at",
        (
            claim.run_id,
            claim.node_id,
            claim.owner,
            claim.lease.request_key,
            claim.lease.seconds,
            claim.renewed_at.isoformat(),
        ),
    )


def same_owner(conn: sqlite3.Connection, attempt_id: str | None, identity: str) -> bool:
    """Report whether the identity is the attempt's owner, or a run of that owner."""
    claim, other = claim_of_run(conn, attempt_id), claim_of_run(conn, identity)
    if claim is None:
        return False
    return claim.owner == (other.owner if other is not None else identity)


def assert_holder(conn: sqlite3.Connection, nodes: Iterable[MikadoNode], run_id: str) -> None:
    """Refuse to change a leased running node for a caller that does not name its attempt."""
    for node in nodes:
        if run_id and node.run_id != run_id:
            raise ValueError(f"attempt {run_id} no longer holds node {node.id}")
        if node.status is not NodeStatus.RUNNING or node.run_id == run_id:
            continue
        if claim := claim_of_run(conn, node.run_id):
            held = claim.describe(datetime.now(UTC))
            raise ValueError(f"node {node.id} is {held}; only a call with that run_id changes it")
