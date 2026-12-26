# Module 7 · Capstone research brief assistant

Build a research assistant that proposes angles, waits for a reviewer, runs an interview workflow for each approved angle, then assembles a brief. It also remembers the reader's preferences and previous topics across threads. Think of a newsroom where the editor approves assignments and the next issue can reuse the reader's preferences.

The sample uses fixed source notes and a deterministic assistant that emits a real LangChain tool call. That keeps the local exercise reproducible without OpenAI, Tavily, or LangSmith credentials. The fixture output demonstrates the workflow and is sample text rather than research about the submitted topic.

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

## 4. Send work out and join the results · Module 4

`dispatch` creates one `Send` per approved angle. Both interview instances run in the same parent step. Within each instance, two source nodes run in parallel and merge their notes before `write_section`.

```text
Parent sends cost       → reference + practitioner → [{"angle": "cost", ...}]
Parent sends operations → reference + practitioner → [{"angle": "operations", ...}]
Parent merges sections  → assemble sorts by angle  → one Markdown brief
```

The two levels have separate reducers. The child merges its own `notes`. The child output schema exposes only `sections`, so parallel children avoid concurrent writes to the parent's scalar `topic` field. The parent reducer collects the one-item lists before `assemble` runs. See [Module 4](../module-4/MODULE_SUMMARY.md).

## 5. Remember the reader across threads · Module 5

The demo gives Sam three kinds of records. The profile stores Sam's name. The instructions record stores the compact formatting preference. The briefs collection stores approved research requests, with a pointer to the most recently approved topic. The update happens after assembly, so a declined draft leaves those records alone.

| Record | Example value |
| --- | --- |
| Profile | `{"name": "Sam"}` |
| Procedural preference | `{"style": "compact"}` |
| Approved request | `{"topic": "Planning a community garden", "angles": ["cost", "operations"]}` |

The sample does direct writes with known fields. To practice [Module 5](../module-5/MODULE_SUMMARY.md)'s extraction lesson, add an opt-in “Remember I prefer headings” request and use a structured profile or Trustcall patch to update the instruction record. Use a trusted identity for `user_id` on a shared deployment.

## 6. Serve the same project · Module 6

With the LangGraph CLI from the course environment, run `langgraph dev` from `module-7/`. Open the Studio URL it prints and select `research_brief`, or connect to the printed API URL from a separate notebook. That server provides its own checkpointer and Store. The profile seeded by the local demo is in a different process, so the API example uses the default format unless you seed the server's Store.

```python
from langgraph_sdk import get_client

client = get_client(url="http://127.0.0.1:2024")
thread_id = (await client.threads.create())["thread_id"]
reader = {"user_id": "reader-1"}

async for event in client.runs.stream(
    thread_id,
    "research_brief",
    input={"messages": [{"role": "user", "content": "Planning a community garden"}]},
    context=reader,
    stream_mode="updates",
):
    print(event.event, event.data)

result = await client.runs.wait(
    thread_id,
    "research_brief",
    command={"resume": {"approved": True, "angles": ["operations"]}},
    context=reader,
)
print(result["brief"])
```

For a deployment exercise, save separate assistant configurations with different reader contexts and use a deliberate same-thread strategy such as `enqueue` when submitting a second request during a run. See the [Module 6 notes](../module-6/MODULE_SUMMARY.md) for assistant configuration, deployment options, and double-texting.
