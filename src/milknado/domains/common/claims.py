"""Values for a leased claim: a named owner holds one node for a limited time."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

DEFAULT_LEASE_SECONDS = 3600
_MAX_LEASE_SECONDS = 86_400


@dataclass(frozen=True, slots=True)
class LeaseRequest:
    """Who asks for a claim. The owner is an opaque identity, such as environment and thread."""

    owner: str
    request_key: str
    seconds: int = DEFAULT_LEASE_SECONDS

    def __post_init__(self) -> None:
        if not self.owner.strip() or not self.request_key.strip():
            raise ValueError("a leased claim needs both owner and request_key")
        if not 1 <= self.seconds <= _MAX_LEASE_SECONDS:
            raise ValueError(f"lease_seconds must be from 1 to {_MAX_LEASE_SECONDS}")


@dataclass(frozen=True, slots=True)
class NodeClaim:
    """One leased attempt at a node."""

    run_id: str
    node_id: int
    lease: LeaseRequest
    renewed_at: datetime

    @property
    def owner(self) -> str:
        return self.lease.owner

    @property
    def expires_at(self) -> str:
        return (self.renewed_at + timedelta(seconds=self.lease.seconds)).isoformat()

    def expired(self, now: datetime) -> bool:
        return now > datetime.fromisoformat(self.expires_at)

    def describe(self, now: datetime) -> str:
        """Name the holder; after expiry, also name the command that frees the node."""
        held = f"held by {self.owner!r} as attempt {self.run_id}"
        if not self.expired(now):
            return f"{held} until {self.expires_at}"
        return f"{held}, but its lease expired at {self.expires_at}; to free it: {self.reclaim}"

    @property
    def reclaim(self) -> str:
        return f"milknado graph reclaim {self.run_id}"
