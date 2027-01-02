"""Milknado MCP worker-run tools — thin registration over milknado.app.run."""

from __future__ import annotations

import logging
from typing import cast

from milknado.adapters import (
    GitAdapter,
    ProcessAdapter,
    TmuxAdapter,
)
from milknado.app.run import (
    InlineRunRequest,
    run_inline,
    run_inline_start,
    validate_worker_cmd,
)
from milknado.domains.common import WorktreeMode
from milknado.domains.common.evidence import parse_evidence
from milknado.domains.common.readiness import AttemptReview
from milknado.domains.dispatch import (
    RUN_ID_RE,
    cancel_run,
    now_iso,
    poll_async_run,
    reconcile_node_status,
    reconcile_run_window,
)
from milknado.mcp._core import (
    Response,
    RunDict,
    build_run_dict,
    mcp,
    open_graph,
    require_worker_run,
    resolve_project_root,
)

_logger = logging.getLogger(__name__)


@mcp.tool()
def milknado_run_inline(
    node_id: int,
    worker_cmd: str | None = None,
    timeout_seconds: int = 600,
    worktree: WorktreeMode = WorktreeMode.ISOLATE,
    merge_back: bool = True,
    allow_protected: bool = False,
    project_root: str = "",
) -> RunDict:
    """Spawn a subprocess worker with the task brief on stdin; capture log and update status.

    worker_cmd defaults to profile.execution_agent (resolved from the node's flavor).
    On exit 0 the node is marked done; on nonzero/timeout it is marked failed.
    Blocks for up to timeout_seconds (default 600). For non-blocking dispatch
    use milknado_run_inline_start / milknado_run_inline_poll.
    Dispatch refuses detached HEAD and protected branches by default. Set
    allow_protected=True to permit a named protected branch; detached HEAD always refuses.


    worktree controls isolation (safe by default): ISOLATE runs the worker in a
    fresh git worktree + branch, and on exit 0 (when merge_back, the default)
    rebase-merges the branch back into the caller's dispatch branch and tears the
    worktree down. merge_back=False leaves the branch/worktree for the caller to
    review or PR (teardown while the run is active happens via milknado_run_cancel;
    a completed merge_back=False worktree must be removed manually via
    `git worktree remove`). THIS_BRANCH runs the worker in the shared checkout —
    the diff lands in the current working tree — and ignores merge_back.
    """
    validate_worker_cmd(worker_cmd)
    root = resolve_project_root(project_root or None)
    graph, cfg = open_graph(root)
    try:
        state = run_inline(
            graph,
            cfg,
            root,
            InlineRunRequest(node_id, worker_cmd, timeout_seconds, worktree, merge_back),
            allow_protected=allow_protected,
        )
        return build_run_dict(state)
    finally:
        graph.close()


@mcp.tool()
def milknado_run_inline_start(
    node_id: int,
    worker_cmd: str | None = None,
    timeout_seconds: int = 600,
    use_tmux: bool = False,
    worktree: WorktreeMode = WorktreeMode.ISOLATE,
    merge_back: bool = True,
    allow_protected: bool = False,
    project_root: str = "",
) -> RunDict:
    """Start a worker asynchronously; returns immediately with a run_id for polling.

    Refuses if the node is already running. Use milknado_run_inline_poll(run_id) to
    check progress; node status is reconciled to done/failed on the first poll
    after the worker exits. use_tmux=True runs the worker inside a named tmux
    window (`milknado attach <run_id>`); fails fast if tmux is unavailable.
    Dispatch refuses detached HEAD and protected branches by default. Set
    allow_protected=True to permit a named protected branch; detached HEAD always refuses.

    worktree controls isolation (safe by default): ISOLATE runs the worker in a
    fresh git worktree + branch; on exit 0 (when merge_back, the default) the
    branch is rebase-merged back into the caller's dispatch branch and the worktree
    torn down. merge_back=False leaves the branch/worktree for the caller (teardown
    while the run is active happens via milknado_run_cancel; a completed
    merge_back=False worktree must be removed manually via `git worktree remove`).
    THIS_BRANCH runs in the shared checkout and ignores merge_back.
    """
    validate_worker_cmd(worker_cmd)
    root = resolve_project_root(project_root or None)
    graph, cfg = open_graph(root)
    try:
        state = run_inline_start(
            graph,
            cfg,
            root,
            InlineRunRequest(node_id, worker_cmd, timeout_seconds, worktree, merge_back),
            use_tmux,
            allow_protected=allow_protected,
        )
        return build_run_dict(state)
    finally:
        graph.close()


@mcp.tool()
def milknado_run_inline_poll(run_id: str, project_root: str = "") -> RunDict:
    """Poll an async run from durable state and attach its deposited result."""
    root = resolve_project_root(project_root or None)
    graph, _cfg = open_graph(root)
    try:
        state = poll_async_run(graph, root, run_id)
        if state["status"] in ("done", "failed"):
            reconcile_node_status(
                graph,
                cast(int, state["node_id"]),
                cast(str, state["status"]),
                run_id=cast(str | None, state.get("run_id")),
            )
        if state["status"] == "done":
            reconcile_run_window(TmuxAdapter(root), state)
        state["result"] = graph.runs.latest_message(run_id, "result")
    finally:
        graph.close()
    state["worktree_preserved"] = state.get("detail")
    return build_run_dict(state)


@mcp.tool()
def milknado_run_list(project_root: str = "", limit: int = 50) -> list[RunDict]:
    """List active and recent runs, newest first.

    Returns superset-schema dicts for up to `limit` runs. Use poll tools for log
    tails; list results keep summary as None.
    """
    root = resolve_project_root(project_root or None)
    graph, _cfg = open_graph(root)
    try:
        return [build_run_dict(r) for r in graph.runs.recent(limit)]
    finally:
        graph.close()


@mcp.tool()
def milknado_run_cancel(run_id: str, project_root: str = "") -> RunDict:
    """Cancel a run and return its final superset-schema state.

    No-ops for terminal runs. Active runs stop and finalize when safe. An owned
    worktree is removed unless fail-closed teardown preserves a dirty or unlanded
    one; `worktree_preserved` then holds that path, else None.
    """
    root = resolve_project_root(project_root or None)
    if not RUN_ID_RE.match(run_id):
        raise ValueError(f"invalid run_id format: {run_id!r}")
    graph, _cfg = open_graph(root)
    try:
        final = cancel_run(graph, GitAdapter(root), ProcessAdapter(), root, run_id)
    finally:
        graph.close()
    return build_run_dict(final)


@mcp.tool()
def milknado_deposit_result(
    run_id: str,
    payload: str,
    project_root: str = "",
    evidence: list[dict[str, str]] | None = None,
) -> Response:
    """Persist a worker's complete deliverable to the run's durable result sink.

    Called by a worker as its final step with its *complete* deliverable in
    `payload` (the full text, not a reference to content that lives only in the
    worker's own context). Stored as a role='result' run message so it survives the
    process boundary; milknado_run_inline_poll returns it under `result`. Returns the
    run_id and the assigned message seq. Refused when the run no longer owns the node.

    `evidence` lists references for the reviewer, each {"kind": ..., "ref": ...}. Kinds:
    "commit" (SHA), "pull_request" (URL), "transcript" and "handoff" (opaque strings).
    """
    if not RUN_ID_RE.match(run_id):
        raise ValueError(f"invalid run_id format: {run_id!r}")
    root = resolve_project_root(project_root or None)
    require_worker_run(run_id)
    refs = parse_evidence(evidence or ())
    graph, _cfg = open_graph(root)
    try:
        seq = graph.deposit_result(run_id, payload, refs)
    finally:
        graph.close()
    return {"run_id": run_id, "seq": seq}


_VALID_REVIEW_VERDICTS = frozenset({"approve", "reject"})


@mcp.tool()
def milknado_deposit_review(
    run_id: str, verdict: str, findings_md: str, project_root: str = "", reviewer: str = ""
) -> Response:
    """Record a review verdict ("approve" or "reject") with its findings in markdown.

    Without `reviewer`, a reviewer worker stores its verdict as a role='review' message on
    its own `run_id`; returns the run_id and the message seq.
    With `reviewer` (your run id or owner identity), `run_id` names the finished attempt
    that you judged. Approve lets its dependents start. Reject returns the same node to
    pending with the findings. The worker that did the work cannot decide.
    Returns the run_id, node_id, and verdict.
    """
    if not reviewer and not RUN_ID_RE.match(run_id):
        raise ValueError(f"invalid run_id format: {run_id!r}")
    if verdict not in _VALID_REVIEW_VERDICTS:
        raise ValueError(
            f"invalid verdict {verdict!r}: must be one of {sorted(_VALID_REVIEW_VERDICTS)}"
        )
    if reviewer.startswith("human:"):
        raise ValueError("a human decides through: milknado graph accept <node_id>")
    root = resolve_project_root(project_root or None)
    require_worker_run(reviewer or run_id)
    graph, _cfg = open_graph(root)
    try:
        if reviewer:
            node_id = graph.attempt_node_id(run_id)
            graph.decide_attempt(node_id, AttemptReview(run_id, reviewer, verdict, findings_md))
            return {"run_id": run_id, "node_id": node_id, "verdict": verdict}
        if graph.runs.get(run_id) is None:
            raise ValueError(f"run {run_id!r} not found")
        seq = graph.runs.deposit_review(run_id, verdict, findings_md, now_iso())
    finally:
        graph.close()
    return {"run_id": run_id, "seq": seq}
