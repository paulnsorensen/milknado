"""Milknado MCP stdio server — graph tools for Cursor, Codex, Gemini CLI, etc."""

from __future__ import annotations

from typing import cast

from milknado.mcp._core import (
    Flavor,
    GraphNodeSummary,
    GraphSummaryResponse,
    Kind,
    TodoStatus,
    mcp,
    open_graph,
    parse_flavor,
    parse_kind,
    parse_todo_status,
    resolve_project_root,
)

__all__ = ["main", "mcp", "open_graph", "resolve_project_root"]


@mcp.tool()
def milknado_graph_summary(
    project_root: str = "",
    status: TodoStatus | None = None,
    kind: Kind | None = None,
    flavor: Flavor | None = None,
    page: tuple[int, int] = (100, 0),
    include_archived: bool = False,
) -> GraphSummaryResponse:
    """Return a bounded page of Mikado nodes filtered in the graph query.

    ``page`` is ``(limit, offset)``. Each node includes id, status, and
    description; no matches returns an empty nodes list. ``include_archived``
    surfaces soft-hidden (archived) nodes; default hides them.
    """
    want_status = parse_todo_status(status) if status is not None else None
    want_kind = parse_kind(kind) if kind is not None else None
    root = resolve_project_root(project_root or None)
    graph, cfg = open_graph(root)
    try:
        want_flavor = parse_flavor(flavor, cfg.flavor_registry) if flavor is not None else None
        return {
            "nodes": cast(
                list[GraphNodeSummary],
                cast(
                    object,
                    graph.get_node_summaries(
                        status=want_status,
                        kind=want_kind,
                        flavor=want_flavor,
                        page=page,
                        include_archived=include_archived,
                    ),
                ),
            )
        }
    finally:
        graph.close()


def main() -> None:
    from milknado.process_logging import configure_stderr_logging

    # the MCP server speaks stdio — logging must never write to stdout, only stderr/file.
    _ = configure_stderr_logging()

    # Importing each tool module registers its @mcp.tool()s on the shared instance.
    from milknado.mcp import (  # noqa: V104
        follow_up,
        github,
        goal_review,
        loop,
        node,
        rebalance,
        run,
        todo,
        todo_mutate,
        wiki,
    )

    _ = (
        follow_up,
        github,
        goal_review,
        node,
        loop,
        rebalance,
        run,
        todo,
        todo_mutate,
        wiki,
    )

    _ = mcp.run(show_banner=False)
