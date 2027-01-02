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

## Acceptance gates dependents

A prerequisite stops blocking only when it is `done` and the last review of that same attempt approves it.[^accept]
The rule covers every edge, including the edge from a parent to its child.
A node that nothing depends on needs no acceptance.

`node_reviews` stays the only review model.
It now stores the judged attempt and the reviewer, so a verdict on an earlier attempt never counts for a later one.

Three paths record a decision:

- the runner's own review step, as `runner-review-agent`;
- `milknado_deposit_review(run_id=<judged attempt>, reviewer=<identity>)`;
- `milknado graph accept NODE_ID [--reject FINDINGS]`, which needs a human at a terminal.

A worker cannot judge its own attempt: a reviewer that equals the attempt or another run of the same node is refused.
Reviewer names are not authenticated. A worker that invents another name is not detected.

A rejection returns the same node to `pending` and keeps the findings, which the next worker brief shows.
An acceptance is final.

When the runner has reviews off, a finished node with dependents waits for a decision, and the run names the nodes that wait.
Automatic acceptance was rejected because it makes `done` and accepted the same again.
A runner review that rejects with `on_reject = "warn"` still merges the work, but it is not an acceptance.

A subtree close exempts only the nodes that the same call closes.
An earlier result without an acceptance still blocks it.
A rule without this exemption was rejected because it disables a subtree close on every decomposed node.

## Leased claims for named owners

`milknado_todo_claim(owner=..., request_key=...)` claims a node for an opaque owner identity, such as an environment ID plus a thread ID.[^lease]

- **Retry**: the same owner and key return the same attempt and checkout. They never create a second attempt.
- **Renew**: the same call renews the lease. A separate renew tool was rejected because a retry already proves the holder.
- **Hold**: only a status change that names the attempt (`run_id`) is applied. This also covers a subtree close.
- **Expiry**: an expired lease keeps its node. `milknado graph reclaim RUN_ID` frees it, and refuses a lease that has not expired.
- **Independence**: the owner, or another run of that owner, cannot accept the attempt.

A leased claim takes no goal-wide fence, so two owners can work sibling nodes under one goal.
It still respects a goal that another owner claimed with `milknado_goal_claim`.

A claim without an owner is unchanged: it takes the goal-wide fence and its process ID decides whether it is alive.
The runner uses this path, so it works without a second program.
Leases live in their own table, `node_claims`, because `task_attempts` counts the runner's retries and has no time limit.

If a retry arrives while the first call still creates the checkout, it is refused.
The alternative, to create the checkout again, could fail and end the first attempt.

## Evidence for the reviewer

`milknado_deposit_result(evidence=[{"kind": ..., "ref": ...}])` stores typed references with the result.[^evidence]
The kinds are `commit` (SHA), `pull_request` (URL), `transcript`, and `handoff`. The last two are opaque strings.

The rows belong to the attempt that `node_reviews` judges.
`explain` shows them on the node, and after acceptance also on the nodes that depend on it.
Milknado checks the shape of a reference, not that the commit or pull request exists.
Free text in the payload was rejected, because a reviewer or a program cannot find a reference in it reliably.

A run that no longer owns the node cannot deposit, with or without evidence.
A runner worker has its own run ID, so it deposits for the run that owns the node.
After an acceptance, the evidence is final.

A claim that gets a worktree records its base commit, so `milknado_node_verify` accepts work that is already committed.
Before that, only a dirty worktree could pass, and a commit SHA was useless as evidence.

The design follows Beads, where one shared blocker predicate serves both claim and close.

[^rule]: src/milknado/domains/graph/_prerequisite_sql.py.
[^paths]: src/milknado/domains/graph/_goal_review_sql.py, `READY_NODE_PREDICATE`; `_transitions.py`, `claim_node` and `mark_terminal`; `_status.py`, `transition_status` and `mark_running`; `_group_policy.py`; tests/test_graph_blockers.py.
[^late]: src/milknado/domains/graph/_status.py, `mark_terminal`; tests/test_graph_blockers.py, `test_prerequisite_added_mid_run_blocks_the_completion`.
[^accept]: src/milknado/domains/graph/_prerequisite_sql.py, `satisfied`; `_acceptance.py`, `decide_attempt`; `_node_reviews.py`; tests/test_graph_acceptance.py.
[^lease]: src/milknado/domains/graph/_leases.py; `_node_claims.py`; src/milknado/domains/common/claims.py; tests/test_graph_leases.py.
[^evidence]: src/milknado/domains/common/evidence.py; src/milknado/domains/graph/_evidence.py; tests/test_graph_evidence.py.

See [graph](./graph.md) for the state machine and [execution](./execution.md) for dispatch.
