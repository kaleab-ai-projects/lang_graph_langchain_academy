# Module 5 · Long-term memory

Think of a desk and a filing cabinet. The desk holds the conversation you're having right now. The cabinet holds preferences and tasks you want to find again even when you start another conversation.

## 1. Checkpointer and Store

A **checkpointer** saves a particular thread's state so it can continue or resume. A **Store** holds records that multiple threads can read if they use the same namespace. In the course, the app uses `user_id` in that namespace. For notebook practice, `InMemoryStore` shares data within the running process. A durable backend preserves records across restarts. See [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence).

```mermaid
flowchart LR
    A[Thread A] --> CA[Checkpoint A]
    B[Thread B] --> CB[Checkpoint B]
    A --> S[Shared store for same user]
    B --> S
```

```python
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()
namespace = ("memory", "reader-1")
store.put(namespace, "preferences", {"memory": "Prefers short reports."})
print(store.get(namespace, "preferences").value)
```

```text
{'memory': 'Prefers short reports.'}
```

A namespace is a tuple that groups records. A key identifies one record inside that group. A new `thread_id` creates a separate conversation. Keeping the same `user_id` lets it load the existing records.

`store.get(namespace, key)` retrieves one known item and returns `None` if it is absent. `store.search(namespace)` returns items in a namespace. Each item's `.value` contains the saved document and its `.key` identifies the record to update or delete. Similarity search is an additional feature that requires an appropriately configured index and embeddings. Searching a namespace alone is enough for the course examples.

```text
Thread A, reader-1 → saves "Prefers short reports."
Thread B, reader-1 → reads the preference on its first turn
Thread C, reader-2 → reads its own namespace and has no such preference
```

Use the thread ID for checkpoint history and the user ID for memory ownership. In the notebooks the user ID is in `config["configurable"]`. The complete sample below passes it as explicit runtime context. On a shared server, choose the namespace from the authenticated identity.

## 2. Semantic memory and procedural memory

Semantic memory records facts, such as the user's preferred name or interests. Procedural memory records guidance for how the assistant should behave, such as “Ask for a deadline before adding a task.” A saved task is application data the agent can act on across threads. The [memory agent](studio/memory_agent.py) keeps profiles, to-dos, and instructions in separate namespaces.

```text
("profile", "reader-1")       → name: Sam
("todo", "reader-1")          → task: draft the garden report
("instructions", "reader-1")  → ask for a deadline before adding tasks
```

## 3. A profile is one evolving record

The [profile lesson](memoryschema_profile.ipynb) puts related user attributes into a single structured record. Load the current profile, extract the new facts, and save the revised profile under the same key.

```text
Before: {"name": "Sam", "interests": ["gardening"]}
Input:  "I also like woodworking."
After:  {"name": "Sam", "interests": ["gardening", "woodworking"]}
```

This shape is convenient when the app wants the whole profile. As the record grows, preserving unchanged fields becomes more important.

## 4. A collection keeps records independently addressable

The [collection lesson](memoryschema_collection.ipynb) stores each memory under its own key. An extractor that recognizes a correction can update an existing record by key. A new fact gets a new key.

```text
Before: todo-1 = {"task": "Buy seeds", "status": "open"}
Input:  "I bought the seeds. Add a reminder to water them."
After:  todo-1 = {"task": "Buy seeds", "status": "done"}
        todo-2 = {"task": "Water the seeds", "status": "open"}
```

## 5. Trustcall helps apply model-generated updates

The course passes a schema, conversation messages, and existing records to a Trustcall extractor. For updates, it can patch existing data and return validated structured responses. In the collection pattern, response metadata can identify which existing document to overwrite. A new record needs its own ID. The memory-agent lesson attaches a listener called `Spy` to inspect the extractor's tool calls.

```text
Observed operation: patch todo-1
Changed field: status → done
Stored record: {"task": "Buy seeds", "status": "done"}
```

The extraction step proposes changes. The graph node persists them through `store.put`.

### What actually goes into the extractor?

The profile example supplies an object keyed by the schema name. The collection example supplies records with their original IDs, so the extractor can target a particular item when applying a patch. The lesson enables inserts on the collection extractor to allow facts with no existing match.

```python
# Profile example, assuming UserProfile and model are defined.
from trustcall import create_extractor

extract_profile = create_extractor(
    model, tools=[UserProfile], tool_choice="UserProfile"
)
result = extract_profile.invoke({
    "messages": messages,
    "existing": {"UserProfile": current_profile},  # Or None for the first write.
})
updated = result["responses"][0].model_dump(mode="json")
store.put(("memory", user_id), "user_memory", updated)
```

For a collection, existing inputs look like `[("todo-1", "ToDo", {"task": "Buy seeds", "status": "open"})]`. Pair each parsed response with its `response_metadata`. The lesson uses `json_doc_id` when provided and generates a new key otherwise.

The `Spy` listener in the lesson records tool calls during extraction. The to-do writer turns those calls into a description of what changed and returns it as a tool response. This gives the final assistant enough information to say that a task was added or updated. The listener is for visibility and produces no stored item on its own.

## 6. The memory agent reads, decides, writes, and replies

`task_mAIstro` reads the profile, to-dos, and instructions before calling the model. If the model requests an `UpdateMemory` tool call, the router selects a writer for the appropriate memory type. The writer saves the change and the graph returns to the assistant for its reply. This extends the tool loop from [Module 1](../module-1/MODULE_SUMMARY.md).

```text
User: "Add a reminder to water the seedlings."
Assistant tool request: UpdateMemory(update_type="todo")
Writer: saves a new to-do record
Assistant: "I've added a reminder to water the seedlings."
```

This write is on the request's hot path, so the response can reflect the saved change immediately. A background writer can instead handle extraction after the response, with a delay before the new memory becomes available.

```mermaid
flowchart LR
    U[New message] --> A[Assistant reads memories]
    A -->|Profile update| P[Write profile]
    A -->|Task update| T[Write tasks]
    A -->|Instruction update| I[Write instructions]
    P --> A
    T --> A
    I --> A
    A -->|Plain reply| E[End]
```

The first memory notebooks run a writer after each answer. The memory agent makes that decision selectively. It requests an `UpdateMemory` tool call with `update_type` and the router chooses one writer. Each writer sends a matching tool response with the original `tool_call_id`. This pairing lets the assistant read the result before it replies. A message with no tool call ends the turn.

## Complete example · A task assistant with two threads

This standalone example uses explicit commands as a deterministic stand-in for model extraction. It exercises the profile, task collection, procedural preference, routing, and memory handoff without API keys. The Trustcall snippet above shows where model-based extraction fits.

```python
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from typing_extensions import TypedDict


class Reader(TypedDict):
    user_id: str


def assistant(state: MessagesState, runtime: Runtime[Reader]):
    latest = state["messages"][-1]
    if isinstance(latest, ToolMessage):
        # The real writer has already saved the update.
        return {"messages": [AIMessage(content=latest.content)]}

    store = runtime.store
    assert store is not None
    user = runtime.context["user_id"]
    command, _, value = latest.content.partition(" ")
    if command in {"name", "add", "done", "style"} and value.strip():
        # The deterministic command parser stands in for bind_tools().
        return {"messages": [AIMessage(content="", tool_calls=[{
            "name": "UpdateMemory",
            "args": {"action": command, "value": value.strip()},
            "id": f"memory-{latest.id}",
        }])]}

    profile = store.get((user, "profile"), "main")
    style = store.get((user, "instructions"), "task_format")
    name = profile.value["name"] if profile else "Reader"
    tasks = sorted(store.search((user, "tasks")), key=lambda item: item.key)
    entries = [f"{item.value['title']} ({item.value['status']})" for item in tasks]
    separator = "; " if style and style.value["format"] == "compact" else "\n"
    task_text = separator.join(entries) or "No tasks yet."
    return {"messages": [AIMessage(content=f"{name}'s tasks: {task_text}")]}


def route(state: MessagesState):
    return "write_memory" if state["messages"][-1].tool_calls else END


def write_memory(state: MessagesState, runtime: Runtime[Reader]):
    store = runtime.store
    assert store is not None
    user = runtime.context["user_id"]
    call = state["messages"][-1].tool_calls[0]
    action, value = call["args"]["action"], call["args"]["value"]
    tasks = (user, "tasks")

    if action == "name":
        store.put((user, "profile"), "main", {"name": value})
        reply = f"Saved profile for {value}."
    elif action == "style":
        store.put((user, "instructions"), "task_format", {"format": value})
        reply = f"Saved {value} task formatting."
    elif action == "add":
        # One store key per task. This lesson uses the title as a simple key.
        store.put(tasks, value, {"title": value, "status": "open"})
        reply = f"Added {value}."
    else:
        item = store.get(tasks, value)
        if item:
            store.put(tasks, item.key, {**item.value, "status": "done"})
        reply = f"Completed {value}." if item else f"Task {value} was not found."

    # Match the tool result to the assistant's tool request.
    return {"messages": [ToolMessage(content=reply, tool_call_id=call["id"])]}


builder = StateGraph(MessagesState, context_schema=Reader)
builder.add_node("assistant", assistant)
builder.add_node("write_memory", write_memory)
builder.add_edge(START, "assistant")
builder.add_conditional_edges("assistant", route, ["write_memory", END])
builder.add_edge("write_memory", "assistant")
graph = builder.compile(checkpointer=InMemorySaver(), store=InMemoryStore())


def send(text, thread_id, user_id):
    result = graph.invoke(
        {"messages": [("human", text)]},
        {"configurable": {"thread_id": thread_id}},
        context={"user_id": user_id},
    )
    print(result["messages"][-1].content)


for message in ["name Sam", "style compact", "add Buy seeds", "add Water plants", "done Buy seeds"]:
    send(message, "first-thread", "sam")

# A new conversation can still find Sam's profile, instructions, and tasks.
send("list", "second-thread", "sam")
send("list", "third-thread", "another-reader")
```

```text
Saved profile for Sam.
Saved compact task formatting.
Added Buy seeds.
Added Water plants.
Completed Buy seeds.
Sam's tasks: Buy seeds (done); Water plants (open)
Reader's tasks: No tasks yet.
```

To use natural-language requests, replace the command parser with a chat model bound to an update schema. Use the profile or collection extractor in the writer and preserve the tool-call pairing.

**Quick recall.** The checkpointer remembers where a thread left off. The Store lets another thread find application data. Use a profile for related attributes and a collection for independently updated records.
