# Module 1: LangGraph Essentials

Module 1 teaches how to turn an LLM call into a **stateful workflow** that can choose tools, repeat work, remember a conversation, and be served as an application.

## The mental model: a smart restaurant

Think of a LangGraph application as a restaurant:

- **State** is the order ticket. It carries information between stations.
- **Nodes** are the stations—the waiter, kitchen, and cashier. Each performs one job.
- **Edges** are the paths between stations.
- **Conditional edges** are decisions such as “send this to the kitchen or answer directly?”
- **Tools** are specialized appliances the chef can choose to use.
- **The LLM** is the head chef: it reads the request and decides what should happen next.
- **A checkpointer** is the order history. It lets the restaurant remember a returning table.
- **`thread_id`** is the table number used to retrieve the correct history.

The key idea is simple: **state holds the information, nodes do the work, and edges control what happens next.**

## How the module builds up

```mermaid
flowchart LR
    A[Simple graph] --> B[LLM chain]
    B --> C[Router]
    C --> D[ReAct agent]
    D --> E[Agent with memory]
    E --> F[Studio and deployment]
```

1. **Simple graph:** define state, nodes, normal edges, and conditional edges.
2. **Chain:** use chat messages as state and give an LLM access to tools.
3. **Router:** let the LLM choose between answering directly and calling a tool.
4. **Agent:** send tool results back to the LLM, creating a reasoning loop.
5. **Memory:** save state with a checkpointer and resume it using a `thread_id`.
6. **Deployment:** test the graph in LangSmith Studio and access it through the LangGraph API/SDK.

## Core concepts

### 1. State is shared memory for one graph run

A node receives the current state and returns only the fields it wants to update.

```python
from typing_extensions import TypedDict

class State(TypedDict):
    text: str

def add_greeting(state: State):
    return {"text": state["text"] + " — hello!"}
```

By default, a returned value replaces the old value. A **reducer** changes that behavior. `MessagesState` uses the `add_messages` reducer, so new messages are appended to the conversation rather than replacing it.

### 2. Nodes work; edges direct

- A **node** is usually a Python function.
- A **normal edge** always goes to the same next node.
- A **conditional edge** chooses the next node from the current state.
- `START` and `END` mark the entry and exit points.
- `compile()` validates the graph and produces an executable graph.
- `invoke()` runs it and returns the final state.

### 3. Messages give conversations structure

The main message types are:

- `SystemMessage`: instructions for the model.
- `HumanMessage`: input from the user.
- `AIMessage`: output from the model; it may contain tool calls.
- `ToolMessage`: the result of executing a tool.

### 4. Binding a tool does not execute it

`llm.bind_tools(tools)` teaches the model each tool's name, description, and input schema. The model may then **request** a tool call. A `ToolNode` performs the actual Python function call and returns a `ToolMessage`.

> Memory hook: binding a tool gives the chef a menu; `ToolNode` is the kitchen that actually cooks.

### 5. Router versus agent

A **router** makes one decision: use a tool or finish. An **agent** adds an edge from the tools back to the assistant, allowing repeated **reason → act → observe** cycles.

```mermaid
flowchart TD
    S([START]) --> A[Assistant / LLM]
    A --> Q{Tool call?}
    Q -- No --> E([END])
    Q -- Yes --> T[ToolNode]
    T --> A
```

This loop is the heart of the ReAct pattern:

- **Reason:** the model decides what is needed.
- **Act:** the selected tool runs.
- **Observe:** the tool result returns to the model.
- The cycle stops when the model produces a normal answer instead of another tool call.

### 6. Checkpoints turn temporary state into conversation memory

Without a checkpointer, each `invoke()` is a fresh interaction. Compile with a checkpointer and reuse the same `thread_id` to continue a conversation.

```mermaid
flowchart LR
    U1[First message] --> T1[Thread 1 checkpoints]
    U2[Follow-up: "multiply that by 2"] --> T1
    U3[Different conversation] --> T2[Thread 2 checkpoints]
```

`MemorySaver` is useful for learning and local experimentation because it stores checkpoints in memory. A durable application should use a persistent checkpointer.

## One example that connects the module

The following graph uses messages as state, binds tools to an LLM, routes tool calls, loops like a ReAct agent, and remembers each conversation by thread.

```python
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition


# Tools: type hints and docstrings become part of their schemas.
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


tools = [add, multiply]
model = ChatOpenAI(model="gpt-4o").bind_tools(
    tools,
    parallel_tool_calls=False,
)
system_message = SystemMessage(
    content="You are a helpful arithmetic assistant. Use tools when needed."
)


# Node: read the message state and append one AIMessage.
def assistant(state: MessagesState):
    response = model.invoke([system_message] + state["messages"])
    return {"messages": [response]}


# Build the workflow.
builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "assistant")
builder.add_conditional_edges("assistant", tools_condition)
builder.add_edge("tools", "assistant")  # The edge that makes it an agent loop.

# Add memory and compile.
graph = builder.compile(checkpointer=MemorySaver())

# The same thread_id continues the same conversation.
config = {"configurable": {"thread_id": "conversation-1"}}

first = graph.invoke(
    {"messages": [HumanMessage(content="Add 3 and 4.")]},
    config,
)
follow_up = graph.invoke(
    {"messages": [HumanMessage(content="Multiply that by 2.")]},
    config,
)

print(follow_up["messages"][-1].content)  # Contains the final answer: 14.
```

## Studio and deployment at a glance

The files in `module-1/studio/` expose compiled graphs for local testing and deployment:

- `langgraph.json` maps graph names to Python graph objects and defines the environment.
- `langgraph dev` starts the local LangGraph API and provides a LangSmith Studio URL.
- **LangSmith Studio** is the visual interface for running and inspecting a graph.
- **LangGraph API** serves the graph, manages runs, and supports persistence.
- **LangGraph SDK** lets Python code create threads and invoke or stream runs.
- **LangSmith Deployment** hosts the API from a GitHub repository and adds monitoring and tracing.

The relationship is:

```mermaid
flowchart LR
    C[Your graph code] --> API[LangGraph API]
    API --> ST[LangSmith Studio]
    API --> SDK[LangGraph SDK client]
    API --> DEP[LangSmith Deployment]
```

## Quick recall

If you remember only five things, remember these:

1. **State carries context.**
2. **Nodes do work.**
3. **Edges choose the path.**
4. **A tool loop turns a router into an agent.**
5. **A checkpointer plus `thread_id` gives the agent memory.**
