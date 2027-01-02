"""Synchronized attempt decisions, mixed into MikadoGraph."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime

from milknado.domains.common.claims import LeaseRequest, NodeClaim
from milknado.domains.common.evidence import EvidenceRef
from milknado.domains.common.readiness import AttemptReview
from milknado.domains.graph import _acceptance, _evidence, _leases
from milknado.domains.graph._analytics_facade import synchronized
from milknado.domains.graph._pipeline import StatusPipeline

__all__ = ["_AttemptFacade"]


class _AttemptFacade:
    _pipeline: StatusPipeline = StatusPipeline(())
    _concurrency_limit: int = 4

    @property
    def _conn(self) -> sqlite3.Connection:  # pragma: no cover
        raise NotImplementedError

    @synchronized
    def claim_leased(
        self, node_id: int, run_id: str, lease: LeaseRequest, *, now: datetime | None = None
    ) -> NodeClaim:
        """Claim a node for a named owner; the same request key returns the same attempt.

        The claim takes no goal-wide fence, so other owners can claim sibling nodes.
        """
        new = NodeClaim(run_id, node_id, lease, now or datetime.now(UTC))
        return _leases.claim(self._pipeline, self._conn, new, self._concurrency_limit)

    @synchronized
    def reclaim_expired(self, run_id: str, *, now: datetime | None = None) -> NodeClaim:
        """Free the node of one named attempt whose lease expired."""
        return _leases.reclaim(self._pipeline, self._conn, run_id, now or datetime.now(UTC))

    @synchronized
    def deposit_result(
        self, run_id: str, payload: str, evidence: Sequence[EvidenceRef] = ()
    ) -> int:
        """Store a result with its references, only for a run that still owns the node."""
        return _evidence.deposit_result(self._conn, run_id, payload, evidence)

    @synchronized
    def rejection_findings(self, node_id: int) -> str | None:
        """Return the findings that an open node must rework, if its last result was rejected."""
        return _acceptance.rejection_findings(self._conn, node_id)

    @synchronized
    def attempt_node_id(self, attempt_id: str) -> int:
        """Return the node that the attempt worked on."""
        return _acceptance.attempt_node_id(self._conn, attempt_id)

    @synchronized
    def decide_attempt(self, node_id: int, review: AttemptReview) -> None:
        """Accept a finished attempt, or reject it and reopen the node."""
        _acceptance.decide_attempt(self._pipeline, self._conn, node_id, review)
