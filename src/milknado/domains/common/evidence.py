"""Typed references that a worker deposits with its result."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Annotated, Literal

import msgspec

EvidenceKind = Literal["commit", "pull_request", "transcript", "handoff"]

_SHAPES = {
    "commit": re.compile(r"[0-9a-f]{7,64}"),
    "pull_request": re.compile(r"https?://[^\s/]+/\S+"),
}
_OPAQUE = re.compile(r"\S(?:.*\S)?")


class EvidenceRef(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """One reference. Transcript and handoff references are opaque to Milknado."""

    kind: EvidenceKind
    ref: Annotated[str, msgspec.Meta(max_length=2000)]

    def __post_init__(self) -> None:
        shape = _SHAPES.get(self.kind, _OPAQUE)
        if not self.ref.isprintable() or shape.fullmatch(self.ref) is None:
            raise ValueError(f"invalid {self.kind} reference {self.ref!r}")


def parse_evidence(raw: Sequence[object]) -> tuple[EvidenceRef, ...]:
    """Validate untrusted references; refuse the whole deposit when one is malformed."""
    try:
        return msgspec.convert(raw, tuple[EvidenceRef, ...])
    except msgspec.ValidationError as exc:
        raise ValueError(f"invalid evidence: {exc}") from exc
