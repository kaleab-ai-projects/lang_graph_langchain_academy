# Module 2: State and Memory

Module 2 explains how to design graph state deliberately, combine concurrent updates safely, control what enters and leaves a graph, and keep long conversations useful without sending the entire history to the model every time.

## The mental model: a well-organized notebook

Think of a LangGraph application as a notebook shared by several workers:

- **The state schema** defines the notebook's sections and the kind of information each section holds.
- **Channels** are the individual state keys, such as `messages`, `summary`, or `answer`.
- **Reducers** are the rules for combining new notes with existing notes.
- **Private state** is scratch paper used only between internal workers.
- **Input and output schemas** define what outsiders may submit and what they receive back.
- **Filtering and trimming** decide how much conversation the model sees for one call.
- **Summarization** replaces old detail with a compact running account.
- **A checkpointer** saves notebook versions so a thread can continue later.

The central idea is: **schemas define the shape of state, reducers define how it changes, and checkpointers define how long it survives.**

## How the module builds up

```mermaid
flowchart LR
    A[State schemas] --> B[Reducers]
    B --> C[Multiple schemas]
    C --> D[Message management]
    D --> E[Conversation summaries]
    E --> F[Persistent database memory]
```

1. **State schemas:** model graph data with `TypedDict`, dataclasses, or Pydantic.
2. **Reducers:** control how updates overwrite, append, merge, replace, or remove values.
3. **Multiple schemas:** separate public input and output from internal working state.
4. **Message management:** delete, filter, or token-trim message history.
5. **Summarization:** preserve older context in compressed form while retaining recent messages.
6. **External memory:** store checkpoints in SQLite so state survives process restarts.

## Core concepts

### 1. A state schema is the graph's data contract

Every node reads from graph state and returns updates to its channels. Module 2 demonstrates three common schema styles:

| Schema | Main benefit | Important limitation |
| --- | --- | --- |
| `TypedDict` | Lightweight dictionary shape and editor/type-checker support | Type hints are not enforced at runtime |
| `dataclass` | Convenient structured Python objects and attribute access | Type hints are not automatically runtime validation |
| Pydantic `BaseModel` | Runtime validation and custom validators | More setup and validation overhead |

```python
from typing import Literal
from typing_extensions import TypedDict


class State(TypedDict):
    name: str
    mood: Literal["happy", "sad"]
```

With dictionary state, a node reads `state["name"]`. With a dataclass or Pydantic object, it reads `state.name`. A node can still return a dictionary containing only the channels it wants to update.

### 2. The default update behavior is replacement

Without a reducer, a new value overwrites the old value for that channel.

```python
def increment(state: State):
    return {"count": state["count"] + 1}
```

Replacement works when only one node writes the channel in a graph step. If parallel branches write the same channel during the same step, LangGraph cannot choose between them and raises `InvalidUpdateError`.

### 3. Reducers make concurrent updates unambiguous

A reducer receives the existing value and a new update, then returns their combined value. Attach one to a channel with `Annotated`.

```python
from operator import add
from typing import Annotated
from typing_extensions import TypedDict


class State(TypedDict):
    values: Annotated[list[int], add]
```

For lists, `operator.add` concatenates updates. This allows parallel nodes to contribute values instead of competing to overwrite the same channel.

A custom reducer is useful when the merge needs special behavior, such as treating `None` as an empty list:

```python
def reduce_list(left: list | None, right: list | None) -> list:
    return (left or []) + (right or [])
```

Reducer design matters because it becomes the update policy for that channel across the graph.

### 4. `MessagesState` provides message-aware updates

`MessagesState` includes a `messages` channel configured with the `add_messages` reducer. It is equivalent to defining the channel manually:

```python
from typing import Annotated
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
```

Unlike plain list concatenation, `add_messages` understands message IDs:

- A message with a new ID is appended.
- A message with an existing ID replaces the older message with that ID.
- A `RemoveMessage` update deletes the message with the matching ID.

Extend `MessagesState` when the graph also needs channels such as `summary`, user preferences, or retrieved context.

```python
from langgraph.graph import MessagesState


class State(MessagesState):
    summary: str
```

### 5. Multiple schemas separate the public contract from internal work

A graph does not have to expose every internal state channel.

```mermaid
flowchart LR
    I[Input schema] --> W[Internal working state]
    W --> O[Output schema]
    W --> P[Private intermediate state]
    P --> W
```

There are two related patterns:

- **Private state:** one node produces temporary data for another node, but that data is excluded from the graph's overall output.
- **Explicit input and output schemas:** `StateGraph` uses an overall internal schema while filtering accepted input and returned output through smaller public schemas.

```python
graph = StateGraph(
    OverallState,
    input_schema=InputState,
    output_schema=OutputState,
)
```

This keeps intermediate notes, routing data, and implementation details out of the graph's external interface.

### 6. Deleting, filtering, and trimming solve different problems

Long conversations increase token cost and model latency. Module 2 presents three ways to control message history:

| Technique | Changes stored state? | Selection rule | Best use |
| --- | --- | --- | --- |
| `RemoveMessage` | Yes | Explicit message IDs | Permanently discard messages |
| List filtering | No | Position or custom logic | Give one model call a smaller view |
| `trim_messages` | No | Token budget and strategy | Fit model input within a token limit |

Filtering can be as simple as invoking the model with `state["messages"][-1:]`. The full list remains in state, but that model call sees only the last message.

Token trimming is more precise:

```python
from langchain_core.messages import trim_messages

messages = trim_messages(
    state["messages"],
    max_tokens=100,
    strategy="last",
    token_counter=model,
    allow_partial=False,
)
```

The tradeoff is context: smaller inputs save tokens, but simply removing older turns can discard useful facts.

### 7. Summarization compresses context instead of forgetting it

The summarizing chatbot keeps two forms of memory:

- A `summary` channel containing a compressed account of older conversation.
- A short `messages` list containing the most recent turns in full detail.

```mermaid
flowchart TD
    S([START]) --> C[Conversation node]
    C --> Q{More than six messages}
    Q -- No --> E([END])
    Q -- Yes --> M[Summarize conversation]
    M --> E
```

The conversation node adds an existing summary to a system message before calling the model. When the message count exceeds the threshold, the summarization node:

1. Creates or extends the running summary.
2. Stores the new text in the `summary` channel.
3. Emits `RemoveMessage` updates for all but the two most recent messages.

This preserves the broad meaning of older turns while limiting the amount of verbatim history sent on later calls.

### 8. Checkpoints provide thread-scoped memory

Graph state is temporary unless the compiled graph uses a checkpointer. A checkpointer saves state after graph steps and groups checkpoints by `thread_id`.

```python
config = {"configurable": {"thread_id": "conversation-1"}}
result = graph.invoke({"messages": [user_message]}, config)
```

Invocations using the same thread ID continue the same conversation. A different thread ID starts or resumes an independent state history.

```mermaid
flowchart LR
    A[New user turn] --> B[Load thread checkpoint]
    B --> C[Run graph nodes]
    C --> D[Save updated checkpoint]
    D --> E[Resume on a later turn]
```

### 9. In-memory and SQLite checkpointers have different lifetimes

`MemorySaver` is convenient for notebooks and local experiments, but its data disappears with the Python process. `SqliteSaver` writes checkpoints to a SQLite database file, so state can be loaded after restarting the notebook or application.

```python
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver


connection = sqlite3.connect(
    "state_db/example.db",
    check_same_thread=False,
)
memory = SqliteSaver(connection)
graph = workflow.compile(checkpointer=memory)
```

SQLite is a practical local persistence option. Production systems that need greater concurrency and operational durability can use another supported checkpointer, such as PostgreSQL.

## One example that connects the module

The core summarizing chatbot combines a custom state schema, message reducers, conditional routing, summary compression, recent-message retention, and checkpointed threads:

```python
from typing import Literal

from langchain_core.messages import HumanMessage, RemoveMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph


model = ChatOpenAI(model="gpt-4o", temperature=0)


class State(MessagesState):
    summary: str


def call_model(state: State):
    messages = state["messages"]
    if summary := state.get("summary", ""):
        messages = [
            SystemMessage(content=f"Earlier conversation: {summary}")
        ] + messages
    return {"messages": [model.invoke(messages)]}


def summarize_conversation(state: State):
    summary = state.get("summary", "")
    instruction = (
        f"Existing summary: {summary}\n\nExtend it with the new messages."
        if summary
        else "Summarize the conversation."
    )
    response = model.invoke(
        state["messages"] + [HumanMessage(content=instruction)]
    )
    removals = [RemoveMessage(id=m.id) for m in state["messages"][:-2]]
    return {"summary": response.content, "messages": removals}


def route(state: State) -> Literal["summarize", "__end__"]:
    return "summarize" if len(state["messages"]) > 6 else END


builder = StateGraph(State)
builder.add_node("conversation", call_model)
builder.add_node("summarize", summarize_conversation)
builder.add_edge(START, "conversation")
builder.add_conditional_edges("conversation", route)
builder.add_edge("summarize", END)

graph = builder.compile(checkpointer=MemorySaver())
```

Replace `MemorySaver` with `SqliteSaver` to make the same thread history survive process restarts.

## Studio at a glance

The `module-2/studio/` directory exposes the summarizing chatbot for local inspection:

- `chatbot.py` defines and compiles the conversation and summarization graph.
- `langgraph.json` registers `./chatbot.py:graph` under the name `chatbot`.
- `.env.example` documents the expected environment configuration.
- `langgraph dev` starts the local API and provides a LangSmith Studio URL.

Studio makes it easier to inspect state transitions, follow the conditional summarization path, and see how the `messages` and `summary` channels change across turns.

## Common pitfalls

- **Assuming type hints validate data:** `TypedDict` and dataclass annotations help tools but do not reject invalid runtime values by themselves.
- **Allowing parallel nodes to overwrite one channel:** use an appropriate reducer when concurrent branches contribute to the same state key.
- **Returning a complete state object from every node:** return only the channels the node updates.
- **Confusing filtering with deletion:** filtering changes one model call's view; `RemoveMessage` changes graph state.
- **Removing old messages without preserving meaning:** use summarization when earlier facts may matter later.
- **Reusing a thread ID for unrelated conversations:** each independent conversation should have its own ID.
- **Expecting `MemorySaver` to survive a restart:** use a persistent checkpointer when state must outlive the process.

## Quick recall

If you remember only six things, remember these:

1. **Schemas define which state channels exist.**
2. **Reducers define how updates to a channel are combined.**
3. **Multiple schemas keep internal state out of the public interface.**
4. **Filtering, trimming, and deleting messages are different operations.**
5. **A running summary keeps context while controlling token growth.**
6. **A checkpointer plus `thread_id` turns graph state into conversation memory.**
