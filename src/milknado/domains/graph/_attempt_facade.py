"""Synchronized attempt decisions, mixed into MikadoGraph."""

from __future__ import annotations

import sqlite3

from milknado.domains.common.readiness import AttemptReview
from milknado.domains.graph import _acceptance
from milknado.domains.graph._analytics_facade import synchronized
from milknado.domains.graph._pipeline import StatusPipeline

__all__ = ["_AttemptFacade"]


class _AttemptFacade:
    _pipeline: StatusPipeline = StatusPipeline(())

    @property
    def _conn(self) -> sqlite3.Connection:  # pragma: no cover
        raise NotImplementedError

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
