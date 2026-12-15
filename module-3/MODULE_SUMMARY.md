# Module 3: Human-in-the-Loop Workflows

Module 3 explains how to observe a running graph, pause it, inspect or edit its saved state, ask a person for approval or feedback, resume execution, and revisit earlier checkpoints.

This guide focuses on the new Module 3 ideas. For the supporting concepts, refer to:

- **Module 1:** graph state, nodes, edges, tool calling, agent loops, and basic checkpointing.
- **Module 2:** `MessagesState`, reducers, message IDs, `RemoveMessage`, threads, and persistent memory.

## Module flow

```mermaid
flowchart LR
    A[Stream execution] --> B[Pause the graph]
    B --> C[Inspect state]
    C --> D[Approve or edit]
    D --> E[Resume execution]
    E --> F[Replay or fork history]
```

## 1. Human-in-the-loop

**Human-in-the-loop**, often shortened to HITL, means deliberately giving a person a place in the graph's execution. The graph can stop before a sensitive action, expose its current state, and wait for a decision.

Module 3 emphasizes three reasons to do this:

1. **Approval:** require permission before a tool or action runs.
2. **Editing:** let a person correct or add information in graph state.
3. **Debugging:** inspect, replay, or change an earlier execution step.

### Example

An expense agent may prepare a payment but stop before the payment tool runs:

```text
User request -> Agent prepares payment -> Pause for approval
                                      -> Approved: run payment
                                      -> Rejected: stop or edit request
```

The important design principle is to place the human checkpoint **before** the irreversible or expensive action.

## 2. Streaming graph execution

`graph.stream()` and `graph.astream()` expose intermediate results while the graph runs. This makes execution observable and gives an application a chance to display progress to a user.

The two main state streaming modes are:

| Mode | What each event contains | Best use |
| --- | --- | --- |
| `updates` | Only the state update produced by the node that just ran | Compact progress and debugging output |
| `values` | The complete graph state after each step | Displaying or inspecting the full current state |

### Example: stream node updates

```python
config = {"configurable": {"thread_id": "conversation-1"}}

for chunk in graph.stream(
    {"messages": [HumanMessage(content="Hello")]},
    config,
    stream_mode="updates",
):
    print(chunk)
```

An update event is generally shaped like this:

```python
{
    "assistant": {
        "messages": [AIMessage(content="Hello! How can I help?")]
    }
}
```

With `stream_mode="values"`, the event contains the full state instead of only the `assistant` node's update.

## 3. Streaming model tokens and events

Graph state streaming happens after graph steps. Token streaming exposes output while a chat model is still generating its response.

`graph.astream_events(..., version="v2")` emits events from inside nodes. Chat model tokens use the event type `on_chat_model_stream`.

Useful event fields include:

- `event`: the event type.
- `name`: the runnable or model name.
- `data`: the event payload.
- `metadata["langgraph_node"]`: the graph node that emitted the event.

### Example: print tokens from one node

```python
async for event in graph.astream_events(
    {"messages": [HumanMessage(content="Explain LangGraph briefly")]},
    config,
    version="v2",
):
    is_token = event["event"] == "on_chat_model_stream"
    is_conversation_node = (
        event["metadata"].get("langgraph_node") == "conversation"
    )

    if is_token and is_conversation_node:
        print(event["data"]["chunk"].content, end="")
```

Filtering by `langgraph_node` matters when several nodes call models and the UI should show tokens from only one of them.

## 4. Static breakpoints

A **static breakpoint** is attached to a known node. The graph pauses immediately before or after that node whenever execution reaches it.

The course uses `interrupt_before` when compiling the graph:

```python
graph = builder.compile(
    checkpointer=memory,
    interrupt_before=["tools"],
)
```

This lets the assistant create a tool call, but prevents `ToolNode` from executing it until a person approves.

> A checkpointer and `thread_id` are required because the graph must save enough state to resume later. Refer to Module 2 for checkpoint and thread fundamentals.

### Example: pause before a tool

```python
thread = {"configurable": {"thread_id": "approval-1"}}
request = {
    "messages": [HumanMessage(content="Multiply 6 and 7")]
}

for state in graph.stream(request, thread, stream_mode="values"):
    state["messages"][-1].pretty_print()

# Execution stops before the tools node.
snapshot = graph.get_state(thread)
print(snapshot.next)  # Usually: ('tools',)
```

Static breakpoints are a good fit when a specific node always requires review, such as payment, database mutation, email sending, or file deletion.

## 5. Inspecting a paused graph

`graph.get_state(config)` returns a `StateSnapshot` for a thread. A snapshot helps the application decide what to show the reviewer and what can happen next.

Important snapshot properties include:

- `values`: the saved state channels and their current values.
- `next`: the node or nodes scheduled to run next.
- `config`: the thread and checkpoint configuration.
- `metadata`: information about the saved step.
- `tasks`: pending work and interruption information.

### Example

```python
snapshot = graph.get_state(thread)

print("Next node:", snapshot.next)
print("Last message:", snapshot.values["messages"][-1])
print("Pending tasks:", snapshot.tasks)
```

For an agent paused before `tools`, the latest `AIMessage` normally contains the proposed tool name and arguments. A review interface can display those arguments before asking for approval.

## 6. Resuming after approval

Passing `None` as input tells LangGraph to continue from the saved checkpoint instead of starting a new request.

### Example

```python
approved = input("Run the proposed tool? (yes/no): ")

if approved.lower() == "yes":
    for state in graph.stream(None, thread, stream_mode="values"):
        state["messages"][-1].pretty_print()
else:
    print("Tool execution cancelled.")
```

The same `thread_id` must be used. A different thread refers to a different checkpoint history.

Resuming may reach another breakpoint later. For example, an agent loop can pause before every tool call, so a multi-tool task may require more than one approval.

## 7. Editing graph state and adding human feedback

`graph.update_state()` applies an update to a saved thread. The normal reducer for each channel still controls how that update is merged.

For `MessagesState`, the `add_messages` reducer behaves as described in Module 2:

- A message without a matching ID is appended.
- A message with an existing ID replaces that message.

### Example A: append a correction

If the graph is paused before the assistant reads the messages, human feedback can be appended:

```python
graph.update_state(
    thread,
    {
        "messages": [
            HumanMessage(content="Correction: multiply 3 by 3 instead.")
        ]
    },
)

for event in graph.stream(None, thread, stream_mode="values"):
    event["messages"][-1].pretty_print()
```

### Example B: replace an existing message

Supply the original message ID to correct it in place:

```python
snapshot = graph.get_state(thread)
original = snapshot.values["messages"][0]

graph.update_state(
    thread,
    {
        "messages": [
            HumanMessage(
                id=original.id,
                content="Multiply 3 and 3",
            )
        ]
    },
)
```

### Example C: represent feedback as a graph node

A no-op node can reserve a clear place for human input:

```python
def human_feedback(state: MessagesState):
    pass


builder.add_node("human_feedback", human_feedback)
builder.add_edge(START, "human_feedback")
builder.add_edge("human_feedback", "assistant")

graph = builder.compile(
    checkpointer=memory,
    interrupt_before=["human_feedback"],
)
```

When feedback arrives, `as_node` records the update as if the placeholder node produced it:

```python
graph.update_state(
    thread,
    {"messages": [HumanMessage(content="Use 3 instead of 2")]},
    as_node="human_feedback",
)
```

This is useful when human participation should be an explicit part of the graph's control flow.

## 8. Dynamic breakpoints

Static breakpoints are configured for a fixed node. A **dynamic breakpoint** is raised from inside a node only when a runtime condition requires attention.

The Module 3 notebook uses `NodeInterrupt` for this pattern:

```python
from langgraph.errors import NodeInterrupt


def validate_input(state: State):
    if len(state["input"]) > 20:
        raise NodeInterrupt(
            f"Input is too long: {state['input']}"
        )
    return state
```

Benefits include:

- The pause can depend on state, model output, tool arguments, cost, risk, or policy.
- The interruption can include a message explaining why review is required.
- Normal cases continue without asking for human involvement.

### Example: correct state before retrying

```python
thread = {"configurable": {"thread_id": "validation-1"}}

for event in graph.stream(
    {"input": "this input is longer than twenty characters"},
    thread,
    stream_mode="values",
):
    print(event)

snapshot = graph.get_state(thread)
print(snapshot.tasks)  # Contains interruption information.

graph.update_state(thread, {"input": "short input"})

for event in graph.stream(None, thread, stream_mode="values"):
    print(event)
```

Resuming without changing the failing state reruns the node and triggers the same interruption again. The human or application must correct the condition first.

## 9. State history and replay

A checkpointer saves snapshots over the life of a thread. `graph.get_state_history(config)` returns those snapshots, with the newest state first.

### Example: browse history

```python
history = list(graph.get_state_history(thread))

for snapshot in history:
    print(
        "checkpoint:",
        snapshot.config["configurable"]["checkpoint_id"],
        "next:",
        snapshot.next,
    )
```

**Replay** means running again from an existing checkpoint without changing its state.

### Example: replay an earlier checkpoint

```python
checkpoint = history[-2]

for event in graph.stream(
    None,
    checkpoint.config,
    stream_mode="values",
):
    print(event)
```

LangGraph recognizes that the checkpoint belongs to an existing execution history and reconstructs the remaining path from that point. Replay is useful for debugging and reproducing behavior.

## 10. Forking from an earlier checkpoint

**Forking** starts from an earlier checkpoint but changes its state before continuing. This creates a new branch in the thread's history.

Replay asks, “What happens again from this saved state?” Forking asks, “What would happen from here if this value were different?”

### Example

```python
history = list(graph.get_state_history(thread))
fork_point = history[-2]
original_message = fork_point.values["messages"][0]

fork_config = graph.update_state(
    fork_point.config,
    {
        "messages": [
            HumanMessage(
                id=original_message.id,
                content="Multiply 5 and 3",
            )
        ]
    },
)

for event in graph.stream(None, fork_config, stream_mode="values"):
    event["messages"][-1].pretty_print()
```

Because the updated message uses the original ID, `add_messages` replaces it instead of appending a second request. The new checkpoint preserves the graph's routing metadata while creating a different future.

## 11. LangGraph API and LangSmith Studio

The same HITL patterns are available when the graph runs through the local LangGraph API:

- Stream a run with `client.runs.stream()`.
- Create and identify threads with `client.threads.create()`.
- Inspect state with `client.threads.get_state()`.
- Edit state with `client.threads.update_state()`.
- Browse checkpoints with `client.threads.get_history()`.
- Resume by streaming with `input=None`.
- Replay or fork by supplying a `checkpoint_id`.
- Add a run-specific static breakpoint through `interrupt_before`.

### Example

```python
from langgraph_sdk import get_client


client = get_client(url="http://127.0.0.1:2024")
thread = await client.threads.create()

async for event in client.runs.stream(
    thread["thread_id"],
    assistant_id="agent",
    input={"messages": [HumanMessage(content="Multiply 2 and 3")]},
    stream_mode="values",
    interrupt_before=["tools"],
):
    print(event.data)

state = await client.threads.get_state(thread["thread_id"])
print(state["next"])
```

The `module-3/studio/` directory exposes two graphs:

- `agent`: the arithmetic tool-calling agent used for streaming, breakpoints, state editing, and time travel.
- `dynamic_breakpoints`: the conditional interruption example.

Run `langgraph dev` from `module-3/studio/`, then open the Studio URL printed by the command.

## Complete example: streaming, dynamic review, correction, approval, and time travel

The following example brings the module together. It builds a tool-calling arithmetic agent that:

1. Streams node updates.
2. Dynamically interrupts when a proposed tool argument is too large.
3. Lets a human replace the proposed tool call in state.
4. Uses a static breakpoint before tool execution for final approval.
5. Resumes the saved thread.
6. Reads checkpoint history for replay or forking.

Tool binding, the agent loop, `MessagesState`, reducers, and `MemorySaver` are kept concise because they were covered in Modules 1 and 2.

```python
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import NodeInterrupt
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode


# Refer to Module 1 for tool binding and the assistant/tool loop.
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


tools = [multiply]
model = ChatOpenAI(model="gpt-4o", temperature=0).bind_tools(tools)
system_message = SystemMessage(
    content="Use the multiply tool for multiplication requests."
)


def assistant(state: MessagesState):
    response = model.invoke([system_message] + state["messages"])
    return {"messages": [response]}


def route_after_assistant(state: MessagesState):
    """Route tool calls through policy review; otherwise finish."""
    return "policy_review" if state["messages"][-1].tool_calls else END


def policy_review(state: MessagesState):
    """Dynamically pause when any integer argument exceeds 100."""
    proposed_call = state["messages"][-1].tool_calls[0]
    arguments = proposed_call["args"]

    if any(
        isinstance(value, int) and abs(value) > 100
        for value in arguments.values()
    ):
        raise NodeInterrupt(
            f"Tool arguments require review: {arguments}"
        )

    return {}


builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_node("policy_review", policy_review)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "assistant")
builder.add_conditional_edges("assistant", route_after_assistant)
builder.add_edge("policy_review", "tools")
builder.add_edge("tools", "assistant")

# Refer to Module 2 for checkpointers and thread-scoped memory.
graph = builder.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["tools"],
)

thread = {"configurable": {"thread_id": "review-demo"}}


# 1. Start and stream. The policy node interrupts because 200 is too large.
for update in graph.stream(
    {"messages": [HumanMessage(content="Multiply 200 and 3")]},
    thread,
    stream_mode="updates",
):
    print(update)


# 2. Inspect the dynamic interruption and proposed tool call.
paused = graph.get_state(thread)
print("Next node:", paused.next)
print("Tasks:", paused.tasks)

proposed_message = paused.values["messages"][-1]
proposed_call = proposed_message.tool_calls[0]
print("Proposed call:", proposed_call)


# 3. Human correction: replace the AIMessage by reusing its message ID.
corrected_message = AIMessage(
    id=proposed_message.id,
    content=proposed_message.content,
    tool_calls=[
        {
            "name": "multiply",
            "args": {"a": 20, "b": 3},
            "id": proposed_call["id"],
            "type": "tool_call",
        }
    ],
)

graph.update_state(
    thread,
    {"messages": [corrected_message]},
)


# 4. Retry policy_review. It passes, then the static tools breakpoint pauses.
for update in graph.stream(None, thread, stream_mode="updates"):
    print(update)

awaiting_approval = graph.get_state(thread)
print("Waiting before:", awaiting_approval.next)  # ('tools',)


# 5. A real application would collect approval from its UI.
approved = True
if approved:
    for update in graph.stream(None, thread, stream_mode="updates"):
        print(update)


# 6. Inspect history. Newest checkpoints are returned first.
history = list(graph.get_state_history(thread))
for snapshot in history:
    checkpoint_id = snapshot.config["configurable"]["checkpoint_id"]
    print(checkpoint_id, "next:", snapshot.next)


# 7. Select the original input checkpoint and replay without changing it.
replay_point = next(
    snapshot
    for snapshot in reversed(history)
    if snapshot.next == ("assistant",)
    and len(snapshot.values.get("messages", [])) == 1
)
for event in graph.stream(
    None,
    replay_point.config,
    stream_mode="values",
):
    print(event)


# 8. Fork from the same checkpoint by replacing an existing message.
message_to_change = replay_point.values["messages"][0]
fork_config = graph.update_state(
    replay_point.config,
    {
        "messages": [
            HumanMessage(
                id=message_to_change.id,
                content="Multiply 4 and 3",
            )
        ]
    },
)

for event in graph.stream(None, fork_config, stream_mode="values"):
    print(event)
```

In a production system, replace `approved = True` with a real review interface and use a durable checkpointer so paused work survives process restarts. Refer to Module 2 for SQLite and other persistent checkpointer options.

## Quick comparison

| Need | Module 3 feature |
| --- | --- |
| Show progress after each node | `stream()` with `updates` or `values` |
| Show model output token by token | `astream_events()` or API message streaming |
| Always review a known node | Static `interrupt_before` breakpoint |
| Pause only when a condition is risky | Dynamic `NodeInterrupt` |
| See why and where execution paused | `get_state()`, `next`, and `tasks` |
| Correct or add saved information | `update_state()` |
| Continue a paused thread | Stream or invoke with `None` and the same config |
| Reproduce an earlier path | `get_state_history()` and replay |
| Try a different path from the past | Update an old checkpoint and fork |

## Quick recall

1. **Streaming makes a running graph observable.**
2. **Static breakpoints pause at developer-selected nodes.**
3. **Dynamic breakpoints pause only when runtime logic requires review.**
4. **A paused graph needs checkpointed state and a stable thread ID.**
5. **`update_state()` uses the same reducers as normal node updates.**
6. **Resume with `None`; do not start a new request.**
7. **Replay keeps the old state, while forking changes it.**
8. **Place approval before the action that creates risk or side effects.**
