"""Values that say why a node is not ready and which command to run next."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Blocker:
    """One prerequisite that still holds back its dependent."""

    node_id: int
    title: str
    state: str
    next_command: str


@dataclass(frozen=True, slots=True)
class AttemptReview:
    """One recorded decision about the result of one attempt at a node.

    ``attempt_id`` is the run that did the work, or None when the node was closed by hand.
    """

    attempt_id: str | None
    reviewer: str
    verdict: str
    findings: str


@dataclass(frozen=True, slots=True)
class AttemptEvidence:
    """One reference that an attempt deposited, for this node or an accepted prerequisite."""

    node_id: int
    attempt_id: str
    kind: str
    ref: str


@dataclass(frozen=True, slots=True)
class NodeReadiness:
    """The answer to "why is this node not ready?" for one node."""

    node_id: int
    title: str
    status: str
    ready: bool
    reason: str
    next_command: str
    blockers: tuple[Blocker, ...]
    unblocks: tuple[int, ...]
    review: AttemptReview | None = None
    evidence: tuple[AttemptEvidence, ...] = ()
