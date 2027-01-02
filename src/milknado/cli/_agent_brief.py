"""The short brief that teaches an agent the claim and acceptance loop."""

AGENT_BRIEF = """\
# Milknado: the work loop

Milknado keeps a graph of nodes. A node can start only when every node it depends on is
done AND accepted. `done` alone does not unblock anything.

Names that end in `(...)` are MCP tools. Lines that start with `milknado` are shell commands.

## 1. Find work

- `milknado_graph_summary(explain=True)` lists every open node, ready nodes first.
- `milknado graph explain` prints the same in a shell.

## 2. Ask why a node is blocked

- `milknado_get_node(node_id=N, explain=True)` or `milknado graph explain N`.
- The answer names each blocker, its state, and the next command. Run that command, or
  choose another node. Do not change a blocker's status to get past it.

## 3. Claim one node

`milknado_todo_claim(node_id=N, owner="<you>", request_key="<new unique text>",
lease_seconds=3600)`

- `owner` is your stable identity, for example environment ID plus thread ID.
- `request_key` identifies this claim. If the call fails or times out, send the same call
  again: you get the same attempt, never a second one.
- Keep the returned `run_id`. Work in `worktree_path` and follow `brief`.
- If another owner holds the node, choose another node.

## 4. Renew before the lease ends

Send the same claim call with the same `request_key`. It returns a new `lease_expires_at`.

An expired lease keeps its node until somebody frees it by name:
`milknado graph reclaim RUN_ID`. Do this only when the owner has stopped.

## 5. Finish and report evidence

1. Commit your work.
2. `milknado_deposit_result(run_id=RUN_ID, payload="<full result>",
   evidence=[{"kind": "commit", "ref": "<SHA>"}])`
   Other kinds: `pull_request` (URL), `transcript`, `handoff`.
3. `milknado_node_verify(run_id=RUN_ID)` must return `ok: true`.
4. `milknado_todo_set_status(node_id=N, status="done", run_id=RUN_ID)`

To give up, use `status="pending"` in the last call.

## 6. Request acceptance

You cannot accept your own work. Give a different agent or a human the `run_id`.

- Another agent: `milknado_deposit_review(run_id=RUN_ID, verdict="approve",
  findings_md="<why>", reviewer="<its identity>")`
- A human at a terminal: `milknado graph accept N`, or add `--reject "<findings>"`.

A reviewer reads the evidence with `milknado graph explain N`, then decides:

- `approve`: the nodes that wait for this node become ready.
- `reject`: the same node returns to pending with the findings. Claim it again with a new
  `request_key`. The nodes that wait for it stay blocked.
"""
