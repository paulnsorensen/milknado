"""Parent outline of one graph snapshot, with the reason each node is not ready."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass

from milknado.domains.common import MikadoNode, NodeKind, NodeStatus
from milknado.domains.graph.goal_review import GoalReviewRecord
from milknado.domains.graph.snapshot_models import GraphSnapshot

_MAX_LISTED = 5
_TITLE_CHARS = 120
_PREREQUISITE_CHARS = 60


def short_title(node: MikadoNode, limit: int = _TITLE_CHARS) -> str:
    """Return the description on one line, cut to `limit` characters."""
    text = " ".join(node.description.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


@dataclass(frozen=True, slots=True)
class GoalOutline:
    nodes: dict[int, MikadoNode]
    children: dict[int | None, list[MikadoNode]]
    prerequisites: dict[int, list[MikadoNode]]
    ready_ids: frozenset[int]
    reviews: dict[int, GoalReviewRecord]  # pending review by goal ID
    paused: dict[int, GoalReviewRecord]  # pending review that pauses each node

    def not_ready_reasons(self, node: MikadoNode) -> list[str]:
        """Explain why a node cannot start, in the terms of `READY_NODE_PREDICATE`."""
        if node.status in (NodeStatus.RUNNING, NodeStatus.DONE) or node.id in self.ready_ids:
            return []
        reasons = self._open_prerequisites(node)
        if review := self.paused.get(node.id):
            reasons.append(f"paused by pending review {review.review_id} of #{review.goal_id}")
        if node.status is NodeStatus.PENDING and not reasons:
            stub = node.kind is NodeKind.GOAL and node.id not in self.children
            reasons.append(
                "goal has no active child nodes"
                if stub
                else "top-level node: not dispatched alone"
            )
        return reasons

    def _open_prerequisites(self, node: MikadoNode) -> list[str]:
        unmet = [p for p in self.prerequisites.get(node.id, ()) if p.status is not NodeStatus.DONE]
        own = [p for p in unmet if p.parent_id == node.id]
        other = [p for p in unmet if p.parent_id != node.id]
        reasons = [
            f"blocked by #{p.id} {short_title(p, _PREREQUISITE_CHARS)}"
            for p in other[:_MAX_LISTED]
        ]
        if len(other) > _MAX_LISTED:
            reasons.append(f"blocked by {len(other) - _MAX_LISTED} more")
        if own:
            listed = ", ".join(f"#{p.id}" for p in own[:_MAX_LISTED])
            more = f" and {len(own) - _MAX_LISTED} more" if len(own) > _MAX_LISTED else ""
            reasons.append(f"blocked by its own children {listed}{more}")
        return reasons

    def lineage(self, node: MikadoNode) -> list[MikadoNode]:
        """Return the node and its ancestors; an empty list means a `parent_id` cycle."""
        chain: dict[int, MikadoNode] = {}
        current: MikadoNode | None = node
        while current is not None:
            if current.id in chain:
                return []
            chain[current.id] = current
            current = None if current.parent_id is None else self.nodes.get(current.parent_id)
        return list(chain.values())

    def open_ids(self) -> set[int]:
        """Return each node whose subtree holds unfinished work or a pending review."""
        return {
            ancestor.id
            for node in self.nodes.values()
            if node.status is not NodeStatus.DONE or node.id in self.reviews
            for ancestor in self.lineage(node)
        }


def _paused(
    children: dict[int | None, list[MikadoNode]], reviews: Sequence[GoalReviewRecord]
) -> dict[int, GoalReviewRecord]:
    paused: dict[int, GoalReviewRecord] = {}
    for review in reviews:
        scope = (review.goal_id,) if review.affected_node_ids is None else review.affected_node_ids
        pending = list(scope)
        while pending:
            node_id = pending.pop()
            if node_id not in paused:
                paused[node_id] = review
                pending.extend(child.id for child in children.get(node_id, ()))
    return paused


def build_goal_outline(
    graph: GraphSnapshot,
    ready_node_ids: Collection[int],
    pending_reviews: Sequence[GoalReviewRecord],
) -> GoalOutline:
    nodes = {node.id: node for node in graph.nodes}
    children: defaultdict[int | None, list[MikadoNode]] = defaultdict(list)
    for node in graph.nodes:
        children[node.parent_id if node.parent_id in nodes else None].append(node)
    prerequisites: defaultdict[int, list[MikadoNode]] = defaultdict(list)
    for edge in graph.edges:
        prerequisites[edge.parent_id].append(nodes[edge.child_id])
    return GoalOutline(
        nodes=nodes,
        children=dict(children),
        prerequisites=dict(prerequisites),
        ready_ids=frozenset(ready_node_ids),
        reviews={review.goal_id: review for review in pending_reviews},
        paused=_paused(children, pending_reviews),
    )
