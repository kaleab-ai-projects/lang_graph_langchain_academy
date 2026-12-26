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

## 6. The memory agent reads, decides, writes, and replies

`task_mAIstro` reads the profile, to-dos, and instructions before calling the model. If the model requests an `UpdateMemory` tool call, the router selects a writer for the appropriate memory type. The writer saves the change and the graph returns to the assistant for its reply. This extends the tool loop from [Module 1](../module-1/MODULE_SUMMARY.md).

```text
User: "Add a reminder to water the seedlings."
Assistant tool request: UpdateMemory(update_type="todo")
Writer: saves a new to-do record
Assistant: "I've added a reminder to water the seedlings."
```

This write is on the request's hot path, so the response can reflect the saved change immediately. A background writer can instead handle extraction after the response, with a delay before the new memory becomes available.

**Quick recall.** The checkpointer remembers where a thread left off. The Store lets another thread find application data. Use a profile for related attributes and a collection for independently updated records.
