"""Pure renderer for one self-contained, size-capped HTML page of the live graph.

The page targets an inline host frame such as T3 Code `html_render`: it has no script, no
external asset, no page background, and no viewport-height unit.
"""

from __future__ import annotations

import html
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from milknado.domains.common import MikadoNode, NodeStatus
from milknado.domains.graph._goal_outline import GoalOutline, short_title

_MAX_NODES = 300  # keeps the page below the 20,000 px height of the host frame
_MAX_DEPTH = 40  # below the HTML parser nesting limit and the Python recursion limit
_MAX_ROW_CHARS = 450_000  # the host accepts 512,000 characters; the rest is page markup
_ROW_MARKUP_CHARS = 120  # list and disclosure tags around one row
_STATES = ("running", "blocked", "failed", "ready", "waiting", "done")  # most urgent first

_STYLE = """
.graph{font:14px/1.45 var(--font-sans,system-ui,sans-serif);color:var(--foreground,#1f2937)}
.graph *{box-sizing:border-box}
.graph p{margin:0 0 6px}
.graph ul{list-style:none;margin:0;padding:0}
.graph ul ul{margin-left:5px;padding-left:12px;border-left:1px solid var(--border,#d1d5db)}
.graph ul ul ul ul ul ul{margin-left:0;padding-left:4px}
.row{display:flex;flex-wrap:wrap;gap:0 10px;padding:5px 0;overflow-wrap:anywhere}
.state{flex:0 0 82px;font-weight:600}
.state::before{content:"";display:inline-block;width:8px;height:8px;margin-right:6px;
border-radius:50%;background:var(--dot,var(--muted-foreground,#6b7280))}
.running{--dot:var(--primary,#2563eb)}
.ready{--dot:var(--success,#15803d)}
.blocked{--dot:var(--warning,#b45309)}
.failed{--dot:var(--destructive,#b91c1c)}
.title{flex:1 1 180px;min-width:0}
.id,.run{font-family:var(--font-mono,ui-monospace,monospace);font-size:12px}
.muted,.id,.kind,.run,summary{color:var(--muted-foreground,#6b7280)}
.graph .why{margin:0}
.why::before{content:"\\21B3";margin-right:5px;color:var(--muted-foreground,#6b7280)}
.review{border:1px solid var(--warning,#b45309);border-radius:var(--radius,6px);padding:0 6px;
font-size:12px;white-space:nowrap}
summary{cursor:pointer;padding:5px 0}
footer{margin-top:10px;font-size:12px}
"""


def _state(outline: GoalOutline, node: MikadoNode) -> str:
    if node.status is not NodeStatus.PENDING:
        return node.status.value
    return "ready" if node.id in outline.ready_ids else "waiting"


def _row(outline: GoalOutline, node: MikadoNode) -> str:
    state = _state(outline, node)
    title = html.escape(short_title(node))
    parts = [
        f'<div class="row"><span class="state {state}">{state}</span><div class="title">'
        + f'<span class="id">#{node.id}</span> {title} <span class="kind">{node.kind.value}</span>'
    ]
    if review := outline.reviews.get(node.id):
        parts.append(f' <span class="review">review {review.review_id} pending</span>')
    if node.status is NodeStatus.RUNNING and node.run_id:
        parts.append(f' <span class="run">run {html.escape(node.run_id)}</span>')
    parts.extend(
        f'<p class="why">{html.escape(reason)}</p>' for reason in outline.not_ready_reasons(node)
    )
    return "".join(parts) + "</div></div>"


def _priority(outline: GoalOutline, node: MikadoNode) -> tuple[bool, int, int]:
    """Rank the nodes that keep their place when the page reaches its cap."""
    return node.id not in outline.reviews, _STATES.index(_state(outline, node)), node.id


def _capped_rows(outline: GoalOutline) -> dict[int, str]:
    """Render rows by priority, each with its ancestors, until the page is full."""
    rows: dict[int, str] = {}
    used = 0
    for node in sorted(outline.nodes.values(), key=lambda node: _priority(outline, node)):
        lineage = outline.lineage(node)
        if not lineage or len(lineage) > _MAX_DEPTH:
            continue
        added = {item.id: _row(outline, item) for item in lineage if item.id not in rows}
        size = sum(len(row) + _ROW_MARKUP_CHARS for row in added.values())
        if len(rows) + len(added) <= _MAX_NODES and used + size <= _MAX_ROW_CHARS:
            rows |= added
            used += size
        if len(rows) == _MAX_NODES:
            break
    return rows


@dataclass(frozen=True, slots=True)
class _Tree:
    outline: GoalOutline
    rows: dict[int, str]
    open_ids: set[int]

    def children(self, parent_id: int | None) -> list[MikadoNode]:
        return [n for n in self.outline.children.get(parent_id, ()) if n.id in self.rows]

    def count(self, nodes: list[MikadoNode]) -> int:
        return sum(1 + self.count(self.children(node.id)) for node in nodes)

    def items(self, nodes: list[MikadoNode]) -> str:
        return "".join(
            f"<li>{self.rows[node.id]}{self.render(self.children(node.id))}</li>" for node in nodes
        )

    def render(self, siblings: list[MikadoNode]) -> str:
        """Render open siblings first, then the finished subtrees in one closed disclosure."""
        if not siblings:
            return ""
        content = self.items([node for node in siblings if node.id in self.open_ids])
        done = [node for node in siblings if node.id not in self.open_ids]
        if done and siblings[0].parent_id in self.rows.keys() - self.open_ids:
            content = self.items(done)  # the disclosure of an ancestor already hides these nodes
        elif done:
            content += (
                f"<li><details><summary>{self.count(done)} done</summary>"
                f"<ul>{self.items(done)}</ul></details></li>"
            )
        return f"<ul>{content}</ul>"


def _tally(outline: GoalOutline, nodes: Sequence[MikadoNode]) -> str:
    counts = Counter(_state(outline, node) for node in nodes)
    return " · ".join(f"{counts[state]} {state}" for state in _STATES if counts[state])


def _summary(outline: GoalOutline, rows: dict[int, str], taken_at: datetime) -> str:
    nodes = list(outline.nodes.values())
    counts = _tally(outline, nodes) or "No nodes in the graph"
    if outline.reviews:
        counts += f" · {len(outline.reviews)} in review"
    summary = (
        f'<p><strong>{counts}</strong><br><span class="muted">'
        f"Snapshot {taken_at.astimezone(UTC):%Y-%m-%d %H:%M:%S} UTC</span></p>\n"
    )
    if hidden := [node for node in nodes if node.id not in rows]:
        summary += (
            f"<p><strong>{len(hidden)} more not shown</strong> ({_tally(outline, hidden)})</p>\n"
        )
    return summary


def render_goal_page(outline: GoalOutline, taken_at: datetime) -> str:
    """Render the live graph as one HTML document below 512,000 characters."""
    rows = _capped_rows(outline)
    tree = _Tree(outline, rows, outline.open_ids())
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>Milknado graph</title>\n<style>{_STYLE}</style>\n</head>\n<body>\n"
        f'<div class="graph">\n{_summary(outline, rows, taken_at)}'
        f"{tree.render(tree.children(None))}\n"
        '<footer class="muted">Ready and waiting nodes have the status pending. A node is '
        "ready when every prerequisite is done and no review pauses it.</footer>\n"
        "</div>\n</body>\n</html>\n"
    )
