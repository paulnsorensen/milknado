"""The one SQL rule for "this prerequisite no longer blocks its dependent"."""

from __future__ import annotations


def satisfied(alias: str) -> str:
    """Return the condition that the prerequisite row ``alias`` satisfies its dependents.

    The latest review of the finished attempt must approve it. Done alone is not enough.
    """
    return (
        f"({alias}.status = 'done' AND COALESCE((SELECT judged.verdict FROM node_reviews judged "
        + f"WHERE judged.node_id = {alias}.id AND judged.attempt_id IS {alias}.run_id "
        + "ORDER BY judged.round DESC LIMIT 1), '') = 'approve')"
    )


def has_open_prerequisite(dependent_id: str) -> str:
    """Return the condition that the node ``dependent_id`` still waits for a prerequisite."""
    return (
        "EXISTS (SELECT 1 FROM edges blocking JOIN nodes prereq ON prereq.id = blocking.child_id "
        + f"WHERE blocking.parent_id = {dependent_id} AND NOT ({satisfied('prereq')}))"
    )
