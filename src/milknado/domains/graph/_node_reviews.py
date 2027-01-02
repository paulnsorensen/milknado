"""Node review rows: one verdict per round, tied to the attempt that it judged."""

from __future__ import annotations

import sqlite3
from typing import TypedDict, cast

from milknado.domains.common.readiness import AttemptReview
from milknado.domains.graph._sqlite_rows import as_tuple, fetchall, fetchone

RUNNER_REVIEWER = "runner-review-agent"

# A review names the attempt that it judged, so a later attempt needs its own decision.
MIGRATIONS = (
    (66, "ALTER TABLE node_reviews ADD COLUMN attempt_id TEXT"),
    (67, "ALTER TABLE node_reviews ADD COLUMN reviewer TEXT"),
    (
        68,
        "CREATE TRIGGER IF NOT EXISTS graph_revision_reviews_insert "
        + "AFTER INSERT ON node_reviews "
        + "BEGIN UPDATE graph_revision SET revision = revision + 1 WHERE id = 1; END",
    ),
)


class NodeReviewRecord(TypedDict):
    node_id: int
    round: int
    verdict: str
    findings: str
    created_at: str


def append_review(
    conn: sqlite3.Connection, node_id: int, review: AttemptReview, created_at: str
) -> int:
    """Append a verdict inside the caller's transaction and return its round."""
    row = fetchone(
        conn,
        "INSERT INTO node_reviews "
        + "(node_id, round, verdict, findings, created_at, attempt_id, reviewer) "
        + "SELECT ?, COALESCE(MAX(round), 0) + 1, ?, ?, ?, ?, ? "
        + "FROM node_reviews WHERE node_id = ? RETURNING round",
        (
            node_id,
            review.verdict,
            review.findings,
            created_at,
            review.attempt_id,
            review.reviewer,
            node_id,
        ),
    )
    if row is None:
        raise RuntimeError("node review insert returned no row")
    return cast(int, as_tuple(row)[0])


def insert_node_review(
    conn: sqlite3.Connection, node_id: int, outcome: tuple[str, str], created_at: str
) -> int:
    """Record the runner's review agent ``(verdict, findings)`` on the current attempt."""
    if not conn.in_transaction:
        _ = conn.execute("BEGIN IMMEDIATE")
    with conn:
        owner = fetchone(conn, "SELECT run_id FROM nodes WHERE id = ?", (node_id,))
        attempt_id = cast(str | None, as_tuple(owner)[0]) if owner is not None else None
        review = AttemptReview(attempt_id, RUNNER_REVIEWER, *outcome)
        return append_review(conn, node_id, review, created_at)


def node_reviews_for_node(conn: sqlite3.Connection, node_id: int) -> list[NodeReviewRecord]:
    rows = fetchall(
        conn,
        "SELECT node_id, round, verdict, findings, created_at "
        + "FROM node_reviews WHERE node_id = ? ORDER BY round",
        (node_id,),
    )
    return [
        {
            "node_id": cast(int, values[0]),
            "round": cast(int, values[1]),
            "verdict": cast(str, values[2]),
            "findings": cast(str, values[3]),
            "created_at": cast(str, values[4]),
        }
        for values in (as_tuple(row) for row in rows)
    ]


def latest_review(conn: sqlite3.Connection, node_id: int) -> AttemptReview | None:
    """Return the newest decision about the node, for whichever attempt it judged."""
    row = fetchone(
        conn,
        "SELECT attempt_id, reviewer, verdict, findings FROM node_reviews "
        + "WHERE node_id = ? ORDER BY round DESC LIMIT 1",
        (node_id,),
    )
    if row is None:
        return None
    values = as_tuple(row)
    return AttemptReview(
        cast(str | None, values[0]),
        cast(str | None, values[1]) or RUNNER_REVIEWER,
        cast(str, values[2]),
        cast(str, values[3]),
    )
