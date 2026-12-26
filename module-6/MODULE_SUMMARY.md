# Module 6 · Serving and using a graph

Think of a restaurant taking orders through an app. The kitchen is the graph. The server accepts orders and keeps track of their progress. Studio is the visual interface and the SDK lets another application place orders in code.

## 1. Register and serve the graph

[The deployment lesson](creating.ipynb) packages Module 5's `task_mAIstro` with its Python dependencies and [graph registration](deployment/langgraph.json). The value `./task_maistro.py:graph` points to the exported Python object. The key `task_maistro` is the name clients use to select it.

```mermaid
flowchart LR
    G[Graph code and configuration] --> A[Agent Server]
    S[Studio] --> A
    K[SDK client] --> A
    A --> P[Threads and store]
```

From the deployment directory, `langgraph dev` is the quick local Studio and API path. The notebook also demonstrates building an image with `langgraph build -t my-image` and launching services with Docker Compose using PostgreSQL and Redis. Follow the lesson's environment setup and use the API address the CLI prints. Use the deployment's authentication settings for a hosted endpoint. See the [CLI reference](https://docs.langchain.com/langsmith/cli).

## 2. Graphs, assistants, threads, and runs

| Concept | What it represents | Example |
| --- | --- | --- |
| Graph | Workflow registered on the server | `task_maistro` |
| Assistant | Saved configuration for a graph | Work to-dos and a professional tone |
| Thread | Checkpointed history for an ongoing interaction | Sam's work-planning thread |
| Run | One execution against an assistant or graph ID | Process “Add a task” |
| Store | Records a graph can load across threads | Tasks in Sam's work namespace |

A thread can have several runs. The existence of a new run doesn't replace the thread's history.

## 3. Call the server and stream the result

The [connecting lesson](connecting.ipynb) shows HTTP access, the Python SDK, and `RemoteGraph`. The SDK exposes server resources such as runs and threads. `RemoteGraph` provides a graph-like interface to a remotely hosted workflow.

In a notebook connected to a running deployment:

```python
from langgraph_sdk import get_client

client = get_client(url="http://127.0.0.1:2024")  # Use your own server URL
thread = await client.threads.create()
thread_id = thread["thread_id"]

async for event in client.runs.stream(
    thread_id,
    "task_maistro",
    input={"messages": [{"role": "user", "content": "What tasks are open?"}]},
    config={"configurable": {"user_id": "reader-1"}},
    stream_mode="updates",
):
    print(event.event, event.data)
```

```text
metadata {'run_id': '...'}
updates {'task_mAIstro': {'messages': ['...serialized assistant message...']}}
```

This output is illustrative. `updates` shows a node's writes, while `values` shows state snapshots. For a background run, use `runs.create`, then inspect it with `runs.get` or wait with `runs.join`. See the [streaming API guide](https://docs.langchain.com/langsmith/streaming).

## 4. Inspect state, resume, and access store records

The [connecting lesson](connecting.ipynb) uses `threads.get_state` to inspect the current snapshot, `threads.get_history` to browse older snapshots, and `threads.copy` to copy a thread. It also shows downstream execution from an earlier checkpoint after an edit. These are server-side forms of the [Module 3](../module-3/MODULE_SUMMARY.md) concepts. A course-style static breakpoint resumes with `input=None`. A dynamic `interrupt()` resumes with a command carrying the reviewer's response, as shown in the capstone.

The SDK can also access the Store directly through `search_items`, `put_item`, and `delete_item`. Use the same namespace that the graph reads. In this lesson the to-do namespace is `("todo", todo_category, user_id)`.

```python
snapshot = await client.threads.get_state(thread_id)
print(snapshot["next"])
```

```text
[]   # Example completed thread with no next node
```

## 5. Reuse one graph with different assistants

The [assistants lesson](assistant.ipynb) creates personal and work configurations for `task_maistro`. The category changes the store namespace and the role text can change the assistant's behavior.

```python
work = await client.assistants.create(
    "task_maistro",
    config={"configurable": {
        "todo_category": "work",
        "user_id": "reader-1",
        "task_maistro_role": "Help the user prioritize work tasks.",
    }},
)
```

Pass `work["assistant_id"]` when starting a run. A personal run can use the same graph code with its own assistant ID and category.

## 6. Choose a policy for double-texting

When a second request arrives on a busy thread, the [double-texting lesson](double-texting.ipynb) explores four choices. This is concurrency between runs on one thread. Module 4's fan-out is concurrency between nodes inside a run.

| Strategy | What happens when request B arrives during A |
| --- | --- |
| `reject` | B is rejected and A continues. |
| `enqueue` | B waits for A to finish. |
| `interrupt` | A is stopped and its saved progress is retained. B starts afterward. |
| `rollback` | A is stopped and its run and checkpoint writes are rolled back. B starts from the restored thread state. |

```python
await client.runs.create(
    thread_id,
    "task_maistro",
    input={"messages": [{"role": "user", "content": "Also add a deadline."}]},
    config={"configurable": {"user_id": "reader-1"}},
    multitask_strategy="enqueue",
)
```

For example, an enqueued deadline update can wait until the task-creation run completes. A thread rollback concerns server-managed state. Design external side effects such as sent messages separately. See the [double-texting reference](https://docs.langchain.com/langsmith/double-texting).

**Quick recall.** Deploy the graph once, configure assistants for different uses, keep conversation progress on a thread, and choose how new runs behave when a thread is busy.
