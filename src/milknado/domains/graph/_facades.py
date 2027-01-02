from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from typing import cast

import milknado.domains.graph._goal_review as _goal_review
import milknado.domains.graph._node_reviews as _node_reviews
import milknado.domains.graph._persistence as _persistence
import milknado.domains.graph._reads as _reads
import milknado.domains.graph._run_persistence as _run_persistence
import milknado.domains.graph._session_persistence as _session_persistence
import milknado.domains.graph._worker_persistence as _worker_persistence
from milknado.domains.common import (
    HelperIdentity,
    ObservationKey,
    RunResult,
    SessionContext,
    SessionEvent,
    SessionView,
    WorkerIdentity,
    WorkerOwner,
)
from milknado.domains.graph._analytics_facade import synchronized
from milknado.domains.graph._command_facade import _CommandFacade
from milknado.domains.graph._facade_base import SubFacade as _SubFacade
from milknado.domains.graph._sqlite_rows import as_tuple, fetchone
from milknado.domains.graph.goal_review import GoalReviewRecord


class _GoalReviewFacade:
    @property
    def _conn(self) -> sqlite3.Connection:  # pragma: no cover
        raise NotImplementedError

    @synchronized
    def pending_goal_reviews(self) -> tuple[GoalReviewRecord, ...]:
        return _goal_review.pending_goal_reviews(self._conn)


class _RunFacade(_SubFacade):
    @synchronized
    def start(  # noqa: PLR0913
        self,
        run_id: str,
        node_id: int,
        log_path: str,
        started_at: str,
        timeout_seconds: int | None,
        pid: int | None = None,
        attempt_id: str | None = None,
    ) -> None:
        _run_persistence.start_run(
            self._conn, run_id, node_id, log_path, started_at, timeout_seconds, pid, attempt_id
        )

    @synchronized
    def finish(self, run_id: str, result: RunResult) -> None:
        _run_persistence.finish_run(self._conn, run_id, result)

    @synchronized
    def record_verification(self, run_id: str, accepted: bool, verified_at: str) -> None:
        _run_persistence.record_verification(self._conn, run_id, accepted, verified_at)

    @synchronized
    def set_pid(self, run_id: str, pid: int) -> None:
        _run_persistence.set_run_pid(self._conn, run_id, pid)

    @synchronized
    def record_worker(self, owner: WorkerOwner, worker: WorkerIdentity) -> None:
        _worker_persistence.record_worker(self._conn, owner, worker)

    @synchronized
    def live_workers(
        self, *, node_id: int | None = None, run_id: str | None = None
    ) -> tuple[_worker_persistence.WorkerRecord, ...]:
        return _worker_persistence.live_workers(self._conn, node_id=node_id, run_id=run_id)

    @synchronized
    def get_worker(self, invocation_id: str) -> _worker_persistence.WorkerRecord | None:
        return _worker_persistence.get_worker(self._conn, invocation_id)

    @synchronized
    def record_helper(self, helper: HelperIdentity) -> None:
        _worker_persistence.record_helper(self._conn, helper)

    @synchronized
    def begin_worker_observation(self, key: ObservationKey) -> None:
        _worker_persistence.begin_observation(self._conn, key)

    @synchronized
    def commit_worker_observation(
        self, key: ObservationKey, descendants: tuple[_worker_persistence.Descendant, ...]
    ) -> None:
        _worker_persistence.commit_observation(self._conn, key, descendants)

    @synchronized
    def ready_helper(self, helper: HelperIdentity, sequence: int) -> bool:
        return _worker_persistence.ready_helper(self._conn, helper, sequence)

    @synchronized
    def end_worker(
        self, invocation_id: str, snapshot_seq: int, helper_generation: int | None = None
    ) -> None:
        _worker_persistence.end_worker(self._conn, invocation_id, snapshot_seq, helper_generation)

    @synchronized
    def get(self, run_id: str) -> _run_persistence.RunRecord | None:
        return _run_persistence.get_run(self._conn, run_id)

    @synchronized
    def for_node(self, node_id: int) -> list[_run_persistence.RunRecord]:
        return _run_persistence.runs_for_node(self._conn, node_id)

    @synchronized
    def latest_terminal(self, node_id: int, run_id: str) -> _run_persistence.RunRecord | None:
        return _run_persistence.latest_terminal_run(self._conn, node_id, run_id)

    @synchronized
    def latest_unowned_terminal(self, node_id: int) -> _run_persistence.RunRecord | None:
        return _reads.latest_unowned_terminal_run(self._conn, node_id)

    @synchronized
    def recent(self, limit: int) -> list[_run_persistence.RunRecord]:
        return _run_persistence.recent_runs(self._conn, limit)

    @synchronized
    def totals(self) -> tuple[int, int, int]:
        row = fetchone(self._conn, _run_persistence.RUN_TOTALS_SQL)
        if row is None:
            raise RuntimeError("run totals query returned no row")
        values = as_tuple(row)
        return cast(int, values[0]), cast(int, values[1]), cast(int, values[2])

    @synchronized
    def deposit_message(self, run_id: str, role: str, body: str, created_at: str) -> int:
        return _run_persistence.deposit_run_message(self._conn, run_id, role, body, created_at)

    @synchronized
    def deposit_review(self, run_id: str, verdict: str, findings: str, created_at: str) -> int:
        return _run_persistence.deposit_review_verdict(
            self._conn, run_id, verdict, findings, created_at
        )

    @synchronized
    def latest_message(self, run_id: str, role: str) -> str | None:
        return _run_persistence.latest_run_message(self._conn, run_id, role)

    @synchronized
    def insert_review(self, node_id: int, verdict: str, findings: str, created_at: str) -> int:
        outcome = (verdict, findings)
        return _node_reviews.insert_node_review(self._conn, node_id, outcome, created_at)

    @synchronized  # noqa: V105 - public graph sub-facade API
    def reviews_for_node(self, node_id: int) -> list[_node_reviews.NodeReviewRecord]:
        return _node_reviews.node_reviews_for_node(self._conn, node_id)


class _SessionFacade(_SubFacade):
    @synchronized
    def start(self, run_id: str, context: SessionContext) -> None:
        _session_persistence.start_session(self._conn, run_id, context)

    @synchronized
    def append(self, run_id: str, event: SessionEvent) -> None:
        _ = _session_persistence.append_session_event(self._conn, run_id, event)

    @synchronized
    def view(self, run_id: str, limit: int = 500) -> SessionView:
        return _session_persistence.view_session(self._conn, run_id, limit)


class _FileFacade(_SubFacade):
    @synchronized
    def claim(self, node_id: int, files: list[str]) -> None:
        conn = self._conn
        _persistence.set_file_ownership(conn, node_id, files, _in_transaction=conn.in_transaction)

    @synchronized
    def for_node(self, node_id: int) -> list[str]:
        return _persistence.get_file_ownership(self._conn, node_id)

    @synchronized
    def for_nodes(self, node_ids: Iterable[int] | None = None) -> dict[int, list[str]]:
        return _persistence.get_file_ownership_map(self._conn, node_ids)


class _GithubFacade(_SubFacade):
    @synchronized
    def attempt(self, goal_id: int) -> _persistence.GithubBindAttempt | None:
        return _persistence.get_github_bind_attempt(self._conn, goal_id)

    @synchronized
    def bind(self, goal_id: int, marker: str, issue_url: str | None, created_at: str) -> None:
        _persistence.set_github_bind_attempt(self._conn, goal_id, marker, issue_url, created_at)

    @synchronized
    def clear(self, goal_id: int) -> None:
        _persistence.clear_github_bind_attempt(self._conn, goal_id)


__all__ = [
    "_CommandFacade",
    "_FileFacade",
    "_GithubFacade",
    "_GoalReviewFacade",
    "_RunFacade",
    "_SessionFacade",
]
