# Adapters — External-System Boundary

Adapters are the infrastructure edge of Milknado's hexagonal architecture. Each
one wraps a single external system and implements a `Protocol` ("port") defined in
`src/milknado/domains/common/protocols.py`. Domain logic depends on the port, never
on the adapter — so the engine can be tested with fakes and the concrete subprocess/
library calls stay quarantined in `src/milknado/adapters/`.

The ports and their adapters:

| Port (protocols.py) | Adapter | External system |
|---|---|---|
| `GitPort` | `git.GitAdapter` | `git` CLI + `mergiraf` |
| `LoopPort` | `loop.LoopAdapter` | `milknado.loop` (vendored engine, subprocess agent loops) |

Code intelligence is not a Milknado adapter boundary. Execution agents inspect repository
content through their own tool allowlists.[^code-intelligence-boundary] Milknado had a `CrgPort`
adapter for `code-review-graph` until 2027-01-02; see the [removal decision](../history/planner-and-crg-removal.md).

## git.py — GitPort

Wraps the `git` CLI via `subprocess` for worktree lifecycle (create/remove/prune),
branch query, commit, squash-and-commit, and rebase. Worker isolation runs each
loop in its own worktree+branch, so this is the boundary for that.

The interesting part is `rebase`: on conflict it parses conflicted paths out of git
output (`_CONFLICT_FILE_RE`), then attempts `mergiraf solve` per file
(`_try_mergiraf_resolve`) for AST-aware auto-resolution. If mergiraf is absent
(`shutil.which`) or any file fails, it falls through. On success it stages and runs
`rebase --continue` with `GIT_EDITOR=true` to skip the editor; on any failure it
aborts. Failure modes are explicit: a successful abort returns
`RebaseResult(success=False, conflicting_files, detail)` (caller decides), but an
abort that *itself* fails raises `RebaseAbortError` — fail-loud, since the worktree
is now in an unknown state. `squash_and_commit` swallows a `merge-base` failure
(soft-reset is best-effort) and only commits when there are staged changes.

## loop.py — LoopPort

The largest adapter (~272 lines). Wraps the vendored `milknado.loop` engine, which
spawns coding-agent subprocesses ("loops") that iterate until a completion
signal. This is where Milknado's parallel execution actually happens.

- **Run lifecycle**: `create_run` builds a `RunConfig` keyed on the constant
  completion signal `MILKNADO_NODE_COMPLETE`; `stop_on_completion_signal=True` makes
  the loop self-terminate when the worker emits `<promise>MILKNADO_NODE_COMPLETE</promise>`.
  If `<project_root>/.mcp.json` exists, the agent command is augmented with
  `--mcp-config` so the worker inherits the same MCP servers.
- **Event plumbing**: a single `RunManager` plus a `QueueEmitter` feeding a
  `queue.Queue`. `wait_for_next_completion` is the executor's blocking wait — it
  drains events, buffers `PROGRESS` events (thread-safe under `_progress_lock`,
  later flushed by `poll_progress_events`), and returns `(run_id, success)` only on a
  `RUN_STOPPED` event for a run in the caller's active set. Success = final status
  `RunStatus.COMPLETED`. A `timeout` raises `CompletionTimeout` (a deadline is
  computed once via `time.monotonic()`); this is the guard against a hung worker
  stalling the whole batch.
- **`verify_spec`**: spins up a *separate, throwaway* `RunManager` in a tempdir to ask
  an agent whether a spec is fully implemented, parsing `<result>done|gaps</result>`
  (+ optional `<goal_delta>`) out of iteration text. The adapter reports facts through
  `VerifySpecResult.outcome`: `done` means verification passed, `gaps` means the agent
  found work, and `unavailable` means verification did not run. The run loop owns policy:
  it completes the root for `done` and keeps the root pending for `gaps` and
  `unavailable`. It reports the gaps; it does not replan (replanning was removed 2027-01-02). Timeouts, unparseable output, and agent failures
  remain explanatory `gaps`.[^verification-outcomes]
- **`generate_loop_md`**: writes the per-node `loop.md` prompt (description,
  context, quality gates, the Mikado "register follow-ups rather than widen scope"
  instruction, and the completion-signal contract). An `OSError` becomes
  `LoopMarkdownWriteError` — fail-loud on a write the loop depends on.

## Gotchas

- Every adapter crosses an external process or library boundary; timed and error paths
  matter. Git and loop operations fail loud when the engine depends on them.
- `LoopPort.create_run` / `get_run` / `list_runs` return `Any` — the loop
  run object is not typed at the port boundary.
- `verify_spec` builds its own `RunManager` rather than reusing the adapter's, so its
  events never reach the shared completion queue.


_Source: PR #423 cure · Updated: 2026-09-07 · Supersedes: prior fail-open missing-verifier behavior_

[^code-intelligence-boundary]: `src/milknado/domains/common/agent_argv.py` (`WORKER_ALLOWED_TOOLS`)
[^verification-outcomes]: `src/milknado/domains/common/protocols.py:21-24`; `src/milknado/adapters/loop.py:207-213`; `src/milknado/domains/execution/run_loop/_verification.py` (`maybe_verify_spec`); PR #423.
