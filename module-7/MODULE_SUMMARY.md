# Module 7 · Capstone research brief assistant

Build a research assistant that proposes angles, waits for a reviewer, runs an interview workflow for each approved angle, then assembles a brief. It also remembers the reader's preferences and previous topics across threads. Think of a newsroom where the editor approves assignments and the next issue can reuse the reader's preferences.

The sample uses fixed source notes and a deterministic assistant that emits a real LangChain tool call. That keeps the local exercise reproducible without OpenAI, Tavily, or LangSmith credentials. Treat the fixture output as practice material. Its findings are fixed regardless of the submitted topic.

- [graph.py](graph.py) defines the parent graph, interview subgraph, tools, review, and memory.
- [demo.py](demo.py) streams the first run, approves it, displays the brief, and starts another thread.
- [langgraph.json](langgraph.json) registers the graph for Studio and SDK access.

## Run the project

From the repository root, run this in the course Python environment:

```bash
python module-7/demo.py
```

For a fresh Python environment, install the [capstone requirements](requirements.txt) first with `python -m pip install -r module-7/requirements.txt`.

```text
Event: assistant
Event: tools
Event: assistant
Event: load_preferences
Event: __interrupt__
Review: {'topic': 'Planning a community garden', 'proposed_angles': ['cost', 'operations'], ...}

# Planning a community garden

- cost: Compare upfront costs. Set a monthly budget.
- operations: Assign an owner for follow-up. Start with a small trial.
...
Cross-thread recall: Sam, reviewing Organizing a seed swap. Previous approved topic: Planning a community garden.
```

## 1. Follow the tool loop · Module 1

```mermaid
flowchart TD
    U[Reader submits topic] --> A[Assistant]
    A -->|Tool call| T[Find research angles]
    T --> A
    A -->|Proposal ready| P[Load preferences]
    P --> R[Review proposal]
    R -->|Approved| W[Conduct interviews in parallel]
    R -->|Rejected| E[End]
    W --> B[Assemble brief]
    B --> M[Save approved topic]
    M --> E
```

On the first pass, `assistant` adds an `AIMessage` with a call to `find_angles`. `tools_condition` directs it to `ToolNode`, which executes the tool and appends a `ToolMessage`. The second assistant pass reads that response and stores the proposed angles. This is the agent loop from [Module 1](../module-1/MODULE_SUMMARY.md).

```text
HumanMessage → AIMessage with tool call → ToolMessage with angles → AIMessage confirming proposal
```

To extend the sample with a model, bind `find_angles` to a chat model and give it the interview-planning prompt. Keep the tool-response step that turns the tool result into the typed `angles` state field.

## 2. Choose what goes in state · Module 2

`BriefState` extends `MessagesState`, so each node can return just its new messages. Most fields, such as `style`, use normal replacement. The parent `sections` field uses a list reducer because the interviews contribute to it concurrently. At the start of each new topic, `Overwrite([])` clears the previous brief's sections while preserving the message history.

For a long conversation, a model-backed version can trim the input it sends to the model or add a separate running summary field. With tool messages, keep tool-call and tool-response pairs together. This demo uses the latest request and stores the transcript for inspection. See [Module 2](../module-2/MODULE_SUMMARY.md).

| Place | Example data | Lifetime |
| --- | --- | --- |
| Parent state | `topic`, approved `angles`, `sections`, `messages`, `brief` | Checkpointed on this thread. A new topic resets the brief and section list. |
| Child state | One `angle` and the notes for that angle | Private to one interview instance except for its declared output. |
| Runtime context | `{"user_id": "reader-1"}` | Supplied by the caller when starting or resuming. The graph uses it for Store lookup. |
| Store | Reader profile, formatting instructions, approved brief records | Shared across that reader's threads for the lifetime of the Store backend. |

To see message updates without printing the full objects, use `[(message.type, message.content) for message in snapshot.values["messages"]]`. The assistant's tool request has a separate `tool_calls` field, so its text content can be empty even when it issued a tool call.

The demo uses an in-memory checkpointer. To practice restarting a paused thread, install `langgraph-checkpoint-sqlite` and compile the graph with `SqliteSaver.from_conn_string("brief-checkpoints.db")` inside its context manager. Reopen the same file and reuse the same thread ID to resume later. The store has its own lifetime and needs a durable backend too if cross-thread memories should survive that restart. See [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence).

## 3. Pause, inspect, and change the plan · Module 3

`review` calls `interrupt()` with the topic and proposed angles. The checkpoint preserves execution while a person decides. The CLI demo shows the interrupt in the updates stream, then resumes with `Command` on the same thread.

```python
result = graph.invoke(
    Command(resume={"approved": True, "angles": ["cost"]}),
    thread,
    context=reader,
)
```

That response chooses only the cost angle. To decline, send `{"approved": False}`. Malformed responses also take the rejection path. The reviewer runs before research and before memory writes. On resume the review node starts from the beginning and the interrupt call yields the reviewer's response. See [Module 3](../module-3/MODULE_SUMMARY.md) and the [interrupt guide](https://docs.langchain.com/oss/python/langgraph/interrupts).

Time-travel exercise in the same session as the local demo: print the pending nodes from `get_state_history(thread)`, then select the checkpoint where `next == ("review",)`. Replay with `graph.invoke(None, checkpoint.config, context=reader)` and submit a different approval when it pauses. To explicitly fork with edited state, change the proposed angles at that checkpoint, attributing the edit to the node just before review:

```python
review_point = next(
    snapshot for snapshot in graph.get_state_history(thread)
    if snapshot.next == ("review",)
)
fork = graph.update_state(
    review_point.config, {"angles": ["operations"]}, as_node="load_preferences"
)
graph.invoke(None, fork, context=reader)
version = graph.invoke(
    Command(resume={"approved": True, "angles": ["operations"]}),
    thread,
    context=reader,
)
print(version["brief"])
```

This branches checkpointed state. The Store is shared, so the approved fork can update the remembered topic and the record for the same request.

```text
Paused values: topic = "Planning a community garden", angles = ["cost", "operations"]
Pending node:  ("review",)
Resume value:  {"approved": true, "angles": ["cost"]}
Review writes: decision = "approve", angles = ["cost"]
```

For a static breakpoint exercise, compile a separate local graph with `interrupt_before=["assemble"]`. After you resume the dynamic review and the workers finish, inspect the merged `sections` at that breakpoint. Continue with `graph.invoke(None, thread, context=reader)` to exercise the two resume styles on the same workflow.

## 4. Send work out and join the results · Module 4

`dispatch` creates one `Send` per approved angle. Both interview instances run in the same parent step. Within each instance, two source nodes run in parallel and merge their notes before `write_section`.

```text
Parent sends cost       → reference + practitioner → [{"angle": "cost", ...}]
Parent sends operations → reference + practitioner → [{"angle": "operations", ...}]
Parent merges sections  → assemble sorts by angle  → one Markdown brief
```

The two levels have separate reducers. The child merges its own `notes`. The child output schema exposes only `sections`, so parallel children avoid concurrent writes to the parent's scalar `topic` field. The parent reducer collects the one-item lists before `assemble` runs. See [Module 4](../module-4/MODULE_SUMMARY.md).

```mermaid
flowchart LR
    D[Dispatch approved angles] --> C[Cost interview]
    D --> O[Operations interview]
    C -->|One section| J[Parent merges sections]
    O -->|One section| J
    J --> A[Sort and assemble Markdown]
```

The cost worker receives `{"topic": "Planning a community garden", "angle": "cost"}`. Its two source nodes each return `{"notes": [one_note]}`. After their join, its public output is:

```python
{"sections": [
    {"angle": "cost", "text": "Compare upfront costs. Set a monthly budget."}
]}
```

Inside the worker, an explicit edge from both source names makes `write_section` wait for both. Outside the worker, the parent waits for all instances scheduled by the same `Send` fan-out before `assemble` sees the merged list. To observe nested updates, add `subgraphs=True` to a local updates stream. Events then carry a namespace alongside their update. That namespace distinguishes the child invocations even though both run the same node names.

## 5. Remember the reader across threads · Module 5

The demo gives Sam three kinds of records. The profile stores Sam's name. The instructions record stores the compact formatting preference. The briefs collection stores approved research requests, with a pointer to the most recently approved topic. The update happens after assembly, so a declined draft leaves those records alone.

| Record | Example value |
| --- | --- |
| Profile | `{"name": "Sam"}` |
| Procedural preference | `{"style": "compact"}` |
| Approved request | `{"topic": "Planning a community garden", "angles": ["cost", "operations"]}` |

The sample does direct writes with known fields. To practice [Module 5](../module-5/MODULE_SUMMARY.md)'s extraction lesson, add an opt-in “Remember I prefer headings” request and use a structured profile or Trustcall patch to update the instruction record. Use a trusted identity for `user_id` on a shared deployment.

The briefs collection uses a key derived from the human request's message ID. A retry of the same save can overwrite that record instead of inserting a duplicate. A new request produces a new key. The separate `last-approved` pointer lets the next thread load one specific record without scanning the collection. If you fork from an old checkpoint and approve again, the same request ID can overwrite the earlier saved entry.

## 6. Serve the same project · Module 6

With the LangGraph CLI from the course environment, run `langgraph dev` from `module-7/`. Open the Studio URL it prints and select `research_brief`. Enter a topic in the message input and supply a reader ID in the run's context. If you prefer the SDK, the [complete Module 6 client](../module-6/MODULE_SUMMARY.md#complete-example--drive-the-capstone-through-agent-server) does the same work and shows how to seed the server's own Store. The local demo's seeded profile lives in its own process.

For a deployment exercise, save separate assistant configurations with different reader contexts and use a deliberate same-thread strategy such as `enqueue` when submitting a second request during a run. See the [Module 6 notes](../module-6/MODULE_SUMMARY.md) for assistant configuration, deployment options, and double-texting.

## Complete local walkthrough · Inspect a run at each boundary

The complete implementation is in [graph.py](graph.py) and [demo.py](demo.py). The script below uses the same graph and inspects its state at additional points. Save it alongside `graph.py` or run it in a notebook with `module-7/` as the working directory. The local checkpointer and Store keep all of the exercise data in this Python process.

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from graph import build_graph


store = InMemoryStore()
reader = {"user_id": "sam"}
store.put(("sam", "profile"), "reader", {"name": "Sam"})
store.put(("sam", "instructions"), "brief", {"style": "compact"})

# Use a static breakpoint as well as the workflow's dynamic review.
graph = build_graph().compile(
    checkpointer=InMemorySaver(),
    store=store,
    interrupt_before=["assemble"],
)


def thread_config(thread_id):
    return {"configurable": {"thread_id": thread_id}}


first = thread_config("garden-brief")
topic = {"messages": [("human", "Plan a garden")]}

# Follow the tool loop until the human-review interrupt arrives.
for update in graph.stream(topic, first, context=reader, stream_mode="updates"):
    print("Update:", next(iter(update)))

snapshot = graph.get_state(first)
print("Pending:", snapshot.next)
print("Proposed:", snapshot.values["angles"])

# Approve both angles. Workers finish before the static assemble breakpoint.
graph.invoke(
    Command(resume={"approved": True, "angles": ["operations", "cost"]}),
    first,
    context=reader,
)
snapshot = graph.get_state(first)
angles = sorted(item["angle"] for item in snapshot.values["sections"])
print(f"Before {snapshot.next[0]}: {angles}")

# A static breakpoint resumes with None. The run now writes the brief and memory.
result = graph.invoke(None, first, context=reader)
print(result["brief"])
print("Saved records:", len(store.search(("sam", "briefs"))))

# A new thread for Sam can read the shared memory and use the same preferences.
second = thread_config("seed-swap-brief")
paused = graph.invoke(
    {"messages": [("human", "Organize a seed swap")]}, second, context=reader
)
print(paused["messages"][-1].content)

# Declining stops before research or Store writes.
graph.invoke(Command(resume={"approved": False}), second, context=reader)
print("Records after decline:", len(store.search(("sam", "briefs"))))
```

Selected output:

```text
Pending: ('review',)
Proposed: ['cost', 'operations']
Before assemble: ['cost', 'operations']
# Plan a garden

- cost: Compare upfront costs. Set a monthly budget.
- operations: Assign an owner for follow-up. Start with a small trial.
Saved records: 1
Sam, reviewing Organize a seed swap. Previous approved topic: Plan a garden.
Records after decline: 1
```

When you can predict each of those outputs, try the fork exercise above with a single approved angle. Then use the complete SDK client in [Module 6](../module-6/MODULE_SUMMARY.md) to see the same graph accessed through the server.
