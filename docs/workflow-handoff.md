# Milknado workflow handoff

Can I open Milknado with no agent running, start a workflow, close the browser,
and come back tomorrow to a result or a question? If I switch computers, I
should still know what is blocked, who owns the attempt and what would release it.

**This handoff resumes the design discussion.** It does not move a live session,
grant access to a host or authorize implementation.

## Start in a fresh checkout

Check out the revision containing this file. Paste this into a new agent session
at the repository root. No prior chat, local database or easy-cheese checkout is needed.

```text
Read AGENTS.md and docs/workflow-handoff.md. Work in Milknado, not the planner.
Trace the two sibling goals below from wiki import through the graph, web
snapshot and readiness display. Show where the prerequisite is preserved or
lost. Sketch the user's view before completion, after completion and after
acceptance. Compare that small first change with connecting a real workflow
host. Recommend the next experiment, name what would disprove it, and ask
me one design question. Stop before changing code or starting workers.
```

**Optional: resume with easy-cheese instead.** Use an installation with Wheypoint
bundle import. From the same checkout, run once (adjust `wp` for your installation):

```sh
wp="$HOME/.agents/skills/wheypoint/scripts/wheypoint.pyz"
python3 "$wp" import docs/workflow-handoff.json --as milknado-workflow-trial
python3 "$wp" resolve milknado-workflow-trial
```

Expect an authoritative record with `next: culture` and no missing context.
Then send `/cheese --continue milknado-workflow-trial` in that checkout.
If the name is taken, choose a new name in all three commands. Do not overwrite
an existing discussion. If verification fails, stop and check the revision and bundle.

## One node, one outcome

[Decision](../.hallouminate/wiki/architecture/web-metaharness-view.md#adr-workflow-delegation-001-one-node-can-cover-a-whole-workflow-status-accepted):
one node **can** represent an entire easy-cheese workflow. Each run is an
attempt. Give a step its own node only if another goal needs its result independently.

| Owner | What it keeps |
| --- | --- |
| Hallouminate | Authored goals, acceptance criteria, decisions and durable lessons |
| easy-cheese | Spec decomposition, curds, their order and checks inside the workflow |
| Milknado | Dependencies between outcomes, attempt ownership, open questions, reviews and accepted results |
| Execution host | Agent sessions, processes, workspaces and runtime events |

Show steps in the frontend without scheduling them again. Pass references to
the goal, acceptance text, source revision, relevant decisions and accepted
input artifacts. Return evidence tied to that attempt and revision, not a
machine-local path or a chat transcript.

Leave planner research in easy-cheese: [graph comparison](https://github.com/paulnsorensen/easy-cheese/pull/999)
and [schedule replay](https://github.com/paulnsorensen/easy-cheese/pull/1049).
The [read-only handoff board](https://github.com/paulnsorensen/easy-cheese/pull/911)
helps find discussions. It need not become a second live goal controller.
None of these proposals needs to land to start this experiment.

## First experiment: show the real blocker

Use the authored roadmap as a test case, not as a claim about live project status.
[Worker messaging (B)](../.hallouminate/wiki/roadmaps/milestone-0-3-0/worker-coordinator-messaging.md)
needs [coordinator identity (A)](../.hallouminate/wiki/roadmaps/milestone-0-3-0/coordinator-run-entity.md)
so an inbound message has a sender. They sit under the same parent.
[Wiki import](../src/milknado/domains/wiki/importer.py) adds a separate edge.
[The dashboard](../web/src/features/metaharness/model/tree.ts) builds children
from `parent_id` and checks those children in `isReady` and `openPrerequisites`.
A sibling is not a child. Trace the server data before changing the tree.

| Event | What B should show, assuming no other blockers |
| --- | --- |
| A is running | Blocked by coordinator identity. Show its owner and the check: can the coordinator resume its claim after a restart? |
| A completes | Still blocked. Link to the proposed evidence and the pending review. |
| Reviewer rejects A or a superseded attempt reports success | Still blocked. Keep the reason and the current attempt visible. |
| Reviewer accepts the current evidence for A | Ready. Link to the accepted proof. Readiness alone does not start B. |

Start here because a mistaken readiness hint is observable without starting a
worker or selecting an engine. Check both the displayed reason and actual
admission. A label change alone cannot establish that B was held back.

## Next experiment: leave and return

Compare **pull** (a harness claims a task, executes it and returns evidence;
see [the existing no-spawn claim](../src/milknado/mcp/node.py)) with **push**
(Milknado asks a host to start and reconcile an attempt). With pull, a worker
must pick up the request. With push, the server must handle lost launch replies.
Keep the local runner as the baseline. T3 is a candidate, not a decision;
MCP is a possible transport, not a guarantee of recovery.

1. Open the [web fixture](../scripts/spikes/t3_web/index.html) locally. Complete A,
   then accept its evidence. Check that only the second action releases B.
2. See the [loopback demo](../scripts/spikes/t3_runtime/README.md) and
   [recovery tests](../tests/spikes/test_t3_runtime.py). They simulate a lost
   launch reply and reject stale completion. Neither fixture runs a live workflow.
3. For a later authorized trial, start A once from the UI. Persist the attempt,
   host and request key before launch. Drop the reply, restart the controller
   and reconnect on another client. Require one host run for that key.
4. Answer a pending question on the same attempt. Do not grant a provider
   permission as a side effect. Verify the table above against real evidence.
5. Disconnect during cancellation. An acknowledgement is not proof of exit.
   If ownership is unknown, reconcile before retry, failover or cleanup.
   Replay a late result after replacement and require no change to B.

The [backend proposal](../.hallouminate/wiki/architecture/web-metaharness-view.md#pluggable-execution-backend-and-state-ownership-proposal)
describes why a remote run cannot simply replace a local process handle.
Before a live trial, decide where the controller persists state, how a second
client authenticates and which operations the host can actually guarantee.
