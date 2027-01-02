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
