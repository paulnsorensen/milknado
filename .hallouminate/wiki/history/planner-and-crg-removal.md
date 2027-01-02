# Decision — Retire the batch planner and code intelligence

On 2027-01-02 the owner retired the batch planner and the code-review-graph (CRG) integration from Milknado.
Milknado keeps the goal graph: nodes, prerequisite edges, claims, reviews, and roadmap import.
Planning and code intelligence belong to the separate easy-cheese project. Nothing was ported there.

## What replaces it

A user or an agent adds each task with `milknado_todo_add`.
`prereqs` names the nodes that must finish first. `files` names the files that the task owns.
No solver derives order or groups changes.

## What was removed

- The batching and planning slices, the CRG adapter, and the `ortools`, `tiktoken`, and `code-review-graph` dependencies.
- The CLI commands `plan`, `index`, and `crg`.
- The MCP tools `milknado_plan_batches` and `milknado_plan_apply`.
- The coordinator commands that proposed a plan and decided a proposal, with their web panel.
- The planning keys in `milknado.toml`. An old key is now ignored, like any other unknown key.
- Automatic replanning after spec verification. Gaps now leave the root pending.

## Consequences

- `milknado init` succeeds with no code-intelligence tool. Before, a missing CRG package or executable made it exit 1.
- Schema steps 40 and 50 are retired gaps. Never reuse those numbers, because an existing database has already recorded them.
- An existing local database still opens. Its old planner tables and columns stay unused.
- The repository `.mcp.json` still lists code-review-graph. That is a developer tool, not a product dependency.

## History

[[planning]], [[batching]], and [[omp-planning-decision]] keep the retired design and its rationale.
[[nih-decisions]] keeps the Tarjan SCC record.
