"""Claim a node on a lease, and free it after the lease expired."""

from __future__ import annotations

import sqlite3
from datetime import datetime

import milknado.domains.graph._goal_review as _goal_review
import milknado.domains.graph._reads as _reads
import milknado.domains.graph._status as _status
from milknado.domains.common import NodeStatus, RunResult
from milknado.domains.common.claims import NodeClaim
from milknado.domains.graph._goal_claims import ancestor_goal_claimed_by_other
from milknado.domains.graph._node_claims import claim_of_request, claim_of_run, save_claim
from milknado.domains.graph._pipeline import StatusPipeline
from milknado.domains.graph._run_persistence import finish_run, get_run


def claim(
    pipeline: StatusPipeline, conn: sqlite3.Connection, new: NodeClaim, concurrency_limit: int
) -> NodeClaim:
    """Claim the node, or answer a repeated request with the attempt that it already has."""
    _ = conn.execute("BEGIN IMMEDIATE")
    with conn:
        if existing := claim_of_request(conn, new.lease):
            return _renew(conn, existing, new)
        _goal_review.assert_admitted(conn, new.node_id)
        foreign = ancestor_goal_claimed_by_other(conn, new.node_id, caller_run_id=new.owner)
        if foreign is not None:
            raise ValueError(
                f"node {new.node_id}'s goal is claimed by {foreign['run_id']!r}; claim refused"
            )
        if not _status.claim_node(
            pipeline,
            conn,
            new.node_id,
            new.run_id,
            now=new.renewed_at.isoformat(),
            concurrency_limit=concurrency_limit,
        ):
            raise ValueError(_refusal(conn, new))
        save_claim(conn, new)
        return new


def _renew(conn: sqlite3.Connection, existing: NodeClaim, request: NodeClaim) -> NodeClaim:
    if existing.node_id != request.node_id:
        raise ValueError(
            f"request_key {request.lease.request_key!r} already claimed node {existing.node_id}"
        )
    node = _reads.get_node(conn, existing.node_id)
    if node is None or node.run_id != existing.run_id:
        raise ValueError(
            f"attempt {existing.run_id} no longer holds node {existing.node_id}; "
            + "use a new request_key for a new attempt"
        )
    if node.status is not NodeStatus.RUNNING:
        return existing
    if get_run(conn, existing.run_id) is None:
        raise ValueError(f"attempt {existing.run_id} is still being set up; retry shortly")
    renewed = NodeClaim(existing.run_id, existing.node_id, request.lease, request.renewed_at)
    save_claim(conn, renewed)
    return renewed


def _refusal(conn: sqlite3.Connection, new: NodeClaim) -> str:
    node = _reads.get_node(conn, new.node_id)
    if node is None:
        return f"node {new.node_id} not found"
    holder = claim_of_run(conn, node.run_id) if node.status is NodeStatus.RUNNING else None
    if holder is not None:
        return f"node {node.id} is {holder.describe(new.renewed_at)}"
    return f"node {node.id} is {node.status.value}; run: milknado graph explain {node.id}"


def reclaim(
    pipeline: StatusPipeline, conn: sqlite3.Connection, run_id: str, now: datetime
) -> NodeClaim:
    """Return the node of one expired lease to pending, and close its run."""
    _ = conn.execute("BEGIN IMMEDIATE")
    with conn:
        held = claim_of_run(conn, run_id)
        if held is None:
            raise ValueError(f"no leased claim has attempt {run_id}")
        node = _reads.get_node(conn, held.node_id)
        if node is None or node.run_id != run_id or node.status is not NodeStatus.RUNNING:
            raise ValueError(f"attempt {run_id} no longer holds node {held.node_id}")
        if not held.expired(now):
            raise ValueError(f"attempt {run_id} is held by {held.owner!r} until {held.expires_at}")
        if not _status.release(pipeline, conn, held.node_id, run_id):
            raise ValueError(f"attempt {run_id} still has a live worker; stop it first")
        run = get_run(conn, run_id)
        if run is not None and run["status"] == "running":
            error = "lease expired and was reclaimed"
            finish_run(
                conn, run_id, RunResult("failed", None, False, now.isoformat(), error=error)
            )
        return held
