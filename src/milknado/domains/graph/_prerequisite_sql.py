"""The one SQL rule for "this prerequisite no longer blocks its dependent"."""

from __future__ import annotations


def satisfied(alias: str) -> str:
    """Return the condition that the prerequisite row ``alias`` satisfies its dependents."""
    return f"{alias}.status = 'done'"


def has_open_prerequisite(dependent_id: str) -> str:
    """Return the condition that the node ``dependent_id`` still waits for a prerequisite."""
    return (
        "EXISTS (SELECT 1 FROM edges blocking JOIN nodes prereq ON prereq.id = blocking.child_id "
        + f"WHERE blocking.parent_id = {dependent_id} AND NOT ({satisfied('prereq')}))"
    )
