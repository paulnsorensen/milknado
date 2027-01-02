# Claims and acceptance

One blocker check decides whether a node can start or close, and every refusal names the blocker and the next command.

## One blocker check

`_prerequisite_sql.satisfied` is the only rule for "this prerequisite no longer blocks its dependent".[^rule]
These paths use it:

- the ready query and the dispatchable count;
- the claim transaction (`claim_node`), which all dispatch paths share;
- the `running` and `done` status writes, which `milknado_todo_set_status` uses;
- the fenced completion write (`mark_terminal`);
- execution-group membership and order.[^paths]

`PrerequisitesIncomplete` carries typed `Blocker` values: node ID, title, state, and next command.
Before this check, `milknado_todo_set_status(status="in_progress")` started a node behind an open prerequisite, and a goal could close over open children.

A subtree close writes children before parents, so each parent sees its children closed.

### A prerequisite that appears during a run

A worker or planner can add a prerequisite to a running node.
The node then finishes as BLOCKED, not DONE, and keeps its run ID.[^late]
The alternative was to raise from the completion path.
That path runs after merge-back, so an exception there would lose the record of merged work.
The alternative of PENDING was also rejected: the runner would dispatch the merged work again and fail its change check.

## Why is this node not ready?

`MikadoGraph.explain_readiness` answers for one node or for every open node, ready nodes first.
`ready` comes from the same query as `get_ready_nodes`, so the two cannot disagree.
The answer gives the reason, the blockers, the next command, and the nodes that this node unblocks.

- CLI: `milknado graph explain [NODE_ID]`.
- MCP: `milknado_get_node(explain=True)` and `milknado_graph_summary(explain=True)`.

The flag is opt-in, so existing responses keep their size.
A new MCP tool was rejected because two read tools could carry the answer.

The design follows Beads, where one shared blocker predicate serves both claim and close.

[^rule]: src/milknado/domains/graph/_prerequisite_sql.py.
[^paths]: src/milknado/domains/graph/_goal_review_sql.py, `READY_NODE_PREDICATE`; `_transitions.py`, `claim_node` and `mark_terminal`; `_status.py`, `transition_status` and `mark_running`; `_group_policy.py`; tests/test_graph_blockers.py.
[^late]: src/milknado/domains/graph/_status.py, `mark_terminal`; tests/test_graph_blockers.py, `test_prerequisite_added_mid_run_blocks_the_completion`.

See [graph](./graph.md) for the state machine and [execution](./execution.md) for dispatch.
