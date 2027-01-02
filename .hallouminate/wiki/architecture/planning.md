# Planning Domain — Goal Decomposition & Manifest

> **Retired 2027-01-02.** Milknado removed the planning slice, the `plan` command, and coordinator plan proposals.
> Users now add tasks and prerequisites explicitly with `milknado_todo_add`.
> The text below is history, and its source paths no longer exist. See the [removal decision](../history/planner-and-crg-removal.md).

The planning slice (`src/milknado/domains/planning/`) turns a natural-language goal
into a Mikado dependency graph. It drives a planning agent (subprocess), parses its
output into a validated manifest, batches the changes, and writes the batches into the
graph as nodes. It is the front half of the engine; the batching slice is the back half.

## Data flow (the launch pipeline)

`Planner.launch(goal, project_root, spec_path=?)` in `planner.py` runs these steps:

1. **Build context** — `build_planning_context` (`context.py`) assembles a markdown
   prompt: goal, compact CRG architecture overview, the existing Mikado graph state, a
   batching-policy note, the v2 manifest schema + instructions, and (optionally) the spec
   text. Each launch writes a unique
   `<root>/.milknado/planning-context-*.md` file.[^goal-context]
2. **Run the agent** — `build_planning_subprocess` (in `domains/common/agent_argv`)
   builds the argv; the agent runs as a subprocess with stdout piped.
3. **Parse manifest** — `parse_manifest_from_output` (`manifest.py`) extracts a single
   fenced ```json block from stdout and validates it. No manifest → `PlanResult` with
   `solver_status="NO_MANIFEST"`.
4. **Optional validation hook** — an external command (`planning_validation_hook`) is fed
   the manifest as JSON on stdin; non-zero exit rejects the plan (`VALIDATION_FAILED`).
5. **Batch** — `run_batching` (`batching_bridge.py`) calls into the batching slice.
6. **Apply to graph** — `apply_batches_to_graph` writes nodes/edges.
7. **Telemetry** — `record_batch_snapshot` appends a JSONL calibration record.

`replan_with_delta` is just `launch` with a delta goal — resume is handled by the context
builder detecting existing nodes, not by a separate code path.

## Coordinator proposal review

The browser coordinator stores a validated `PlanGoal` manifest as a pending proposal.
It applies the proposal only after human approval.
The proposal panel shows changes, dependencies, relationships, and durable status.
Rejection leaves the graph unchanged.[^1]

The coordinator captures the graph revision before it reads planning input.
A graph change during planning prevents proposal storage.
Approval marks the proposal `applying`, then checks its revision inside the graph-owned SQLite write transaction.
That transaction covers every batch graph write.
Stale proposals do not apply.
Interrupted application requires manual recovery.[^2]

Every proposal database phase and planning journal write uses the graph synchronization lock.
Snapshot readers use the same lock and shared SQLite connection.
An unlocked connection context can otherwise roll back another approval's graph transaction.
External proposal generation, batch preparation, and telemetry remain outside synchronization.[^shared-planning]
The shared-connection regression checks retained nodes, applied status, and the accepted journal after reopening the database.[^shared-planning-test]

The ordinary CLI still calls `Planner.launch` and applies its validated manifest immediately.
Do not use that path for browser coordinator approval.[^3]

[^1]: src/milknado/domains/coordinator/planning_workflow.py:24-50; web/src/features/coordinator/CoordinatorPresentation.tsx:7-33.
[^2]: src/milknado/domains/coordinator/planning_workflow.py:60-86,88-109; src/milknado/domains/graph/_plan_transaction.py:19-28.
[^3]: src/milknado/domains/planning/planner.py:70-125; src/milknado/app/plan.py:248-257.
[^shared-planning]: src/milknado/domains/coordinator/control.py:96-115; src/milknado/domains/coordinator/planning_workflow.py:27-50,60-122; src/milknado/domains/coordinator/projection.py:112-122.
[^shared-planning-test]: tests/coordinator/test_shared_planning_transactions.py:100-139,84-97.

## The manifest (`manifest.py`)

`PlanChangeManifest` is the validated contract between agent and engine. Version string
`milknado.plan.v2` (`MANIFEST_VERSION`) is checked exactly — a mismatch rejects the
manifest. Fields: `goal`, `goal_summary` (becomes the root node description; every
executor reads it), optional `spec_path`, a tuple of `FileChange`, and a tuple of
`NewRelationship`.

Parsing is **fail-loud at the boundary** (Principle 1/2): every field is type-checked and
on any violation the parser logs a warning and returns `None` rather than raising. Key
invariants enforced during parse:

- `edit_kind` ∈ {add, modify, delete, rename}; `new_relationships[].reason` ∈
  {new_file, new_import, new_call, new_type_use} — closed enums.
- Change `id`s are unique; every `depends_on` id and every relationship endpoint must
  reference a known change id.
- `goal`, `goal_summary`, and each change `description` must be non-empty.
- `hash_anchors` (before/after edit-span hashes) and per-change `dependencies` are
  optional but, if present, fully validated.

`FileChange`, `SymbolRef`, `HashAnchors`, `NewRelationship` etc. are imported from the
batching slice (`change.py`) — the manifest reuses the batching domain's types rather than
defining its own. `manifest_to_dict` serializes back for the validation hook payload.

## Context assembly (`context.py`)

`build_planning_context` joins independent section builders with blank lines. Notable
shape decisions:

- **CRG degradation, not failure**: if CRG is unavailable, the architecture section
  prints a `_(... skipped)_` marker and planning continues. `_safe_ensure_crg` in
  `planner.py` catches CRG init failures and proceeds without structural edges.
- **Resume awareness**: `resuming = len(graph.get_all_nodes()) > 0`. The instructions
  section switches to "do NOT recreate existing nodes" and the graph section dumps
  progress counts, failed nodes (need re-planning), and ready-to-execute nodes.
- **Schema is embedded in the prompt** — `_instructions_section` ships the full v2 JSON
  schema, enum constraints, granularity guidance ("emit file-level changes, let the solver
  batch"), and the MCP-targeting note (require repository inspection for real hash anchors).
- Guard: `spec_text == ""` raises — callers must pass `None` to omit the spec, never empty.



## Goal planning context isolation and replay

Goal planning context isolation preserves each goal's review context across distinct planner launches.[^goal-context]
Each real `Planner.launch` writes a new retained context file.
Another launch cannot overwrite that file through the planner's former shared filename.[^goal-context]
A completed coordinator proposal replay returns its stored manifest and context path without starting another planner.[^goal-context-replay]

PR #518's context isolation repair is merged.
This proposal behavior describes the PR #520 implementation.

## Bridge into batching (`batching_bridge.py`)

`run_batching` calls `plan_batches` with `budget=DUMB_ZONE_BUDGET` (120K) and a 10s time
limit. `apply_batches_to_graph` then materializes the `BatchPlan`:

- If `parent_id is None` (fresh graph), it creates a goal-root node from `goal_summary`
  and attaches root batches to it; raises `ValueError` if goal/goal_summary are empty.
  If a graph already has a root, batches attach under the existing parent — no new root.
- Each batch becomes one node (carrying `oversized` and `batch_index`). Inter-batch
  `depends_on` become graph edges; the lexicographically-smallest dep is the primary
  parent. Batches with no deps attach to the root/parent. File ownership is set per node.
- Empty manifest returns `[goal_root_id]` (fresh) or `[]` (existing parent).

`PlanResult` summarizes the run: `nodes_created`, `batch_count`, `oversized_count`,
`solver_status`, `change_count`, plus `success`/`exit_code`.

## Telemetry (`telemetry.py`)

`record_batch_snapshot` appends one JSONL line to `.milknado/calibration.jsonl` per plan:
change/batch/oversized counts, solver status, symbol-spread max/mean, relationship count.
Uses a single atomic `os.write()` on an `O_APPEND` fd so concurrent appends from parallel
processes never interleave. **Never raises** — telemetry must not block the planner; OS
errors are swallowed with a warning.

## Mega-batch detection (domain-owned)

`BatchPlan.mega_batch_change_count` (`domains/batching/change.py`) is the canonical
mega-batch signal: it scans **all** batches and returns the largest change count exceeding
`MEGA_BATCH_THRESHOLD = 5`, else `None`. Detection is owned by the plan producer; both
entrypoints read the property and choose their own **reaction**:

- **MCP** (`_plan_batches_impl`) raises `MegaBatchAborted` when any batch exceeds the
  threshold and `force_single_batch` is False — autonomous, fail-fast.
- **CLI** (`_plan_summary`) appends a mega-batch note to the plan summary — human-in-loop,
  non-fatal.

The CLI-reports / MCP-aborts split is intentional (milknado#90, resolved-by-design: a human
watching the CLI can eyeball the report; an autonomous MCP caller has no human, so it fails
fast). Detection is domain-owned *by construction*; reaction stays per-entrypoint policy.

Keep this distinct from `Batch.oversized` / `oversized_count` — that is a **token-budget**
signal (`DUMB_ZONE_BUDGET`), not a change count. The two must not be folded.
`MEGA_BATCH_THRESHOLD` is an uncalibrated heuristic ("one batch = one loop = one
review unit"); tune it in `change.py` if calibration data appears.

**History.** This replaced a caller-shadowed guard: `check_mega_batch` lived in `planner.py`,
was promoted public in #111 only so the MCP entrypoint could reach it across the slice
boundary, and was never wired into `Planner.launch` — an encapsulation smell a diff-scoped
`/age` pass graded as clean. It also early-returned unless the plan had exactly one batch, so
a multi-batch plan holding one oversized batch passed silently. The producer-owned property
fixes both. See `history/review-lessons.md` § "Review scope: diff-scoped review can't see an
inherited encapsulation smell" and
[easy-cheese#110](https://github.com/paulnsorensen/easy-cheese/issues/110).

[^goal-context]: src/milknado/domains/planning/planner.py:179-190.
[^goal-context-replay]: src/milknado/domains/coordinator/planning_workflow.py:27-35; src/milknado/domains/coordinator/plans.py:20-53.

## Planning pipeline extraction for runtime reuse

Milknado planning and code intelligence have an extraction boundary before graph mutation.
The public application `plan_batches` function returns a serialized batch plan without creating graph nodes.
The batching bridge separately applies tasks, dependencies, and file claims.[^runtime-seam]

[T3 Code](../sources/t3-code.md) provides outside-MCP thread control that could run planner and worker agents.
That runtime capability does not remove Milknado's reviewed graph application, dependency admission, or result acceptance.
A successful T3 command records intent, not accepted project work.[^t3-intent]

The full `Planner` remains coupled to agent subprocess launch, graph context, and graph application.
Milknado wraps the external `code-review-graph` store and tooling; it does not implement that intelligence engine.
The reusable value is manifest validation, impact-informed dependencies, batching, and context policy.[^runtime-coupling]

Extraction is a research option, not an approved architecture change.
A live trial must reject premature dependent work and false acceptance after a successful provider turn.
No such trial runs in this source-review pass.

[^runtime-seam]: src/milknado/app/plan_batches.py:85-116; src/milknado/domains/planning/batching_bridge.py:17-113; verified at c9250b8f039e4c06b38df728c3aade180a489614.
[^t3-intent]: https://github.com/pingdotgg/t3code/blob/6ab633f6d6e8273f08a060137ab64463638787ce/apps/server/src/orchestration-v2/EventSink.ts (lines 314-340 and 814-864, verified 2026-11-17).
[^runtime-coupling]: src/milknado/domains/planning/planner.py:70-125; src/milknado/adapters/crg.py:61-165; src/milknado/domains/batching/graph_build.py:27-97; src/milknado/domains/batching/solver.py:211-271.

_Source: prior PR #518/#520 evidence plus pinned Milknado and T3 Code comparison · Updated: 2026-11-17 · Supersedes: prior shared-context and unlocked-persistence behavior only; no runtime replacement decision._
