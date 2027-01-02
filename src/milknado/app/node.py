"""Application-layer policy for harness-session node claiming.

The MCP ``milknado_goal_*`` / ``milknado_todo_claim`` / ``milknado_node_verify``
tools stay thin registration veneers; the model/tool resolution, session-owner
token resolution, and worktree provisioning (the policy + adapter wiring) live
here so the entry module constructs no adapters and holds no policy inline.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

from milknado.domains.common import (
    GitOperationError,
    NodeStatus,
    RunFenceLostError,
    RunResult,
    SessionContext,
    resolve_flavor_profile,
    resolve_worker_tools,
)
from milknado.domains.dispatch import (
    create_isolated_worktree,
    current_branch_or_none,
    discard_isolated_worktree,
    now_iso,
)
from milknado.domains.graph import CLAIM_ROLE

if TYPE_CHECKING:
    from milknado.domains.common import FlavorOverride, MikadoNode, MilknadoConfig
    from milknado.domains.common.claims import LeaseRequest, NodeClaim
    from milknado.domains.graph import MikadoGraph

__all__ = [
    "GOAL_OWNER_ENV_VAR",
    "_claim_run",
    "_held_checkout",
    "_provision_claim_run",
    "_release_failed_claim",
    "_resolve_model",
    "_resolve_node_tools",
    "_resolve_owner",
]

_logger = logging.getLogger(__name__)

# Native claims carry CLAIM_ROLE so domain completion transitions can distinguish
# them from subprocess runs that use the same run table.
_MODEL_FLAG_RE = re.compile(r"--model[= ]+(\S+)")

# Session owner-token env var (ADR-003): a coordinator claiming a GOAL passes an
# explicit `owner`, but sub-agents it dispatches inherit process env (subprocess
# semantics, MILKNADO_NODE_ID precedent) rather than being told the token
# out-of-band. Reading it as a fallback lets a sub-agent call milknado_goal_release
# (or re-claim) without the coordinator threading `owner` through every dispatch.
GOAL_OWNER_ENV_VAR = "MILKNADO_GOAL_OWNER"


def _resolve_model(execution_agent: str) -> str:
    """Extract the model from the resolved execution command, defaulting to sonnet.

    The claim returns `model` as a structured field so the harness need not
    infer it from the command line.
    """
    match = _MODEL_FLAG_RE.search(execution_agent)
    return match.group(1) if match else "sonnet"


def _resolve_node_tools(cfg: MilknadoConfig, override: FlavorOverride | None) -> tuple[str, ...]:
    """Resolve the worker tool allowlist for a claimed node.

    Mirrors the subprocess execution_agent precedence (resolve_flavor_profile):
    a per-flavor ``override.tools`` (built from the family default) wins, else the
    GLOBAL ``[milknado.worker.tools]`` for the family, else the family default. An
    ``override.tools`` of ``[]`` is intentional (empty allowlist) and is honored —
    only ``None`` inherits.
    """
    if override is not None and override.tools is not None:
        tools = resolve_worker_tools(cfg.agent_family, list(override.tools))
    else:
        family_tools = cfg.worker_tools.get(cfg.agent_family)
        tools = resolve_worker_tools(
            cfg.agent_family, list(family_tools) if family_tools is not None else None
        )
    return tools


def _resolve_owner(owner: str) -> str:
    """Resolve the session owner token: explicit `owner` wins, else GOAL_OWNER_ENV_VAR."""
    explicit = owner.strip()
    if explicit:
        return explicit
    return os.environ.get(GOAL_OWNER_ENV_VAR, "").strip()


def _provision_claim_run(
    graph: MikadoGraph,
    root: Path,
    node: MikadoNode,
    run_id: str,
    worktree: bool | None,
    cfg: MilknadoConfig,
) -> tuple[Path | None, str | None]:
    """Provision the claimed node's worktree (or in-place run) and stamp CLAIM_ROLE.

    Return the worktree path (None for in-place runs) and the worker's branch.

    On any failure the claim is released with a fenced terminal write so the
    node is not stranded RUNNING; the exception is re-raised for the caller.
    """
    from milknado.adapters import GitAdapter

    profile = resolve_flavor_profile(cfg, node.flavor)
    use_worktree = profile.worktree if worktree is None else worktree
    wt_path: Path | None = None
    branch: str | None = None
    try:
        if use_worktree:
            isolated = create_isolated_worktree(
                GitAdapter(root), root, node.id, node.description, cfg.worktree_pattern
            )
            wt_path = isolated.worktree_path
            branch = isolated.worker_branch
            graph.set_worktree(node.id, run_id, str(wt_path), isolated.worker_branch)
            graph.runs.start(run_id, node.id, str(wt_path), now_iso(), None)
            # The base lets the verifier see committed work, not only a dirty worktree.
            graph.sessions.start(
                run_id,
                SessionContext(
                    family=cfg.agent_family, cwd=str(wt_path), base_oid=isolated.base_oid
                ),
            )
        else:
            branch = current_branch_or_none(GitAdapter(root))
            graph.runs.start(run_id, node.id, str(root), now_iso(), None)
        # Stamp the claim marker so the done-transition gate fires
        # for this run even before its first verify (fail-closed), while
        # leaving subprocess runs — which never carry it — exempt.
        _ = graph.runs.deposit_message(run_id, CLAIM_ROLE, "", now_iso())
    except Exception:
        # Claim succeeded but worktree/run setup failed: release the claim with a
        # fenced terminal write so the node is not stranded RUNNING.
        if not graph.mark_terminal(node.id, run_id, NodeStatus.FAILED):
            raise RuntimeError(f"startup terminal node write lost its fence for node {node.id}")
        raise
    return wt_path, branch


def _claim_run(
    graph: MikadoGraph, node_id: int, run_id: str, lease: LeaseRequest | None
) -> NodeClaim | None:
    """Claim for a named owner on a lease, or for this process when nobody is named."""
    if lease is not None:
        return graph.claim_leased(node_id, run_id, lease)
    graph.claim_node_for_dispatch(node_id, run_id, now=now_iso())
    return None


def _held_checkout(graph: MikadoGraph, node_id: int) -> tuple[Path | None, str | None]:
    """Return the checkout that the node's attempt already has."""
    node = graph.get_node(node_id)
    if node is None or node.worktree_path is None:
        return None, None
    return Path(node.worktree_path), node.branch_name


def _release_failed_claim(
    graph: MikadoGraph,
    root: Path,
    claim: tuple[int, str],
    worktree: tuple[Path, str] | None,
) -> None:
    """Release a provisioned claim whose later setup failed; call from an except block.

    Remove the worktree and its branch, then fail the node with a fenced terminal write so it is
    not stranded RUNNING. The caller re-raises the original exception.
    """
    from milknado.adapters import GitAdapter

    node_id, run_id = claim
    cleanup_error: GitOperationError | None = None
    if worktree is not None:
        try:
            discard_isolated_worktree(GitAdapter(root), *worktree)
        except GitOperationError as error:
            cleanup_error = error
    try:
        graph.runs.finish(
            run_id,
            RunResult(
                status="failed",
                exit_code=-1,
                timed_out=False,
                ended_at=now_iso(),
                error="brief render failed",
            ),
        )
    except RunFenceLostError:
        _logger.info("claim failure run already finalized: run_id=%s", run_id)
    if not graph.mark_terminal(node_id, run_id, NodeStatus.FAILED):
        raise RuntimeError(f"startup terminal node write lost its fence for node {node_id}")
    if cleanup_error is not None:
        raise cleanup_error
