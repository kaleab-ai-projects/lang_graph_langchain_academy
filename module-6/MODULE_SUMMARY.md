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

The registration file answers three build questions. The `graphs` object points to exported graph objects, `dependencies` identifies what to install, and an optional `env` entry points local development to an environment file. Configure secrets through environment variables or the deployment's secret settings. The source file defines the workflow while the server exposes it through HTTP.

| Command or artifact | Role in the deployment lesson |
| --- | --- |
| `langgraph dev` | Start the graph locally and print API and Studio links. |
| `langgraph build -t my-image` | Build a container image for the app. |
| `docker compose up` | Start the services defined in the Compose file. |
| PostgreSQL | Persist server-managed data such as checkpoint history and store records. |
| Redis | Supports server coordination and background runs in the illustrated setup. |

The course provides [a Compose example](deployment/docker-compose-example.yml). Check its image name and environment settings before running that exercise.

## 2. Graphs, assistants, threads, and runs

| Concept | What it represents | Example |
| --- | --- | --- |
| Graph | Workflow registered on the server | `task_maistro` |
| Assistant | Saved configuration for a graph | Work to-dos and a professional tone |
| Thread | Checkpointed history for an ongoing interaction | Sam's work-planning thread |
| Run | One execution against an assistant or graph ID | Process “Add a task” |
| Store | Records a graph can load across threads | Tasks in Sam's work namespace |

A thread can have several runs. The existence of a new run doesn't replace the thread's history.

```text
Graph:     task_maistro
Assistant: work configuration
Thread:    Monday planning
Run A:     Add a task to review the budget
Run B:     Give that same task a deadline
```

Use the assistant ID when you need a saved configuration. Reuse the thread ID to continue its conversation. Use the run ID to inspect a particular execution. A user ID used by the graph to scope memory serves a separate purpose.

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

Choose the method based on what the calling application needs.

| Method | When the caller gets control back | Typical use |
| --- | --- | --- |
| `runs.create` | After the server accepts the run and returns its ID. | Queue work and check it later. |
| `runs.stream` | The client consumes events as the run progresses. | Show intermediate updates in a UI. |
| `runs.wait` | After the run returns its result or reaches an interruption. | Get a result without consuming progress events. |

For an HTTP mental model, `threads.create()` corresponds to a request to create a thread, and the SDK's streaming call sends the graph or assistant ID and input to that thread's runs endpoint. With `RemoteGraph`, code calls a graph-like object backed by that same Agent Server. Studio can inspect a thread that the SDK created.

## 4. Inspect state, resume, and access store records

The [connecting lesson](connecting.ipynb) uses `threads.get_state` to inspect the current snapshot, `threads.get_history` to browse older snapshots, and `threads.copy` to copy a thread. It also shows downstream execution from an earlier checkpoint after an edit. These are server-side forms of the [Module 3](../module-3/MODULE_SUMMARY.md) concepts. A course-style static breakpoint resumes with `input=None`. A dynamic `interrupt()` resumes with a command carrying the reviewer's response, as shown in the capstone.

The SDK can also access the Store directly through `search_items`, `put_item`, and `delete_item`. Use the same namespace that the graph reads. In this lesson the to-do namespace is `("todo", todo_category, user_id)`.

The history lesson uses an earlier checkpoint as a starting point. Copying a thread creates a separate thread with copied state. Updating state at an older checkpoint creates a new branch of state history. Save the returned checkpoint reference when you want to run from that particular update.

```python
# Select a checkpoint with pending work for a replay or edit.
history = await client.threads.get_history(thread_id)
pending = next((entry for entry in history if entry["next"]), None)
if pending:
    print(pending["checkpoint"], pending["next"])
```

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

The lesson also shows searching, updating, and deleting assistant configurations. Changing a role prompt updates the assistant configuration. Conversation state and stored tasks are governed by the selected thread and Store namespace.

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

Try two requests close together on the same thread to exercise this behavior. If the first finishes before the second arrives, the second is an ordinary run. A separate thread can progress independently.

## Complete example · Drive the capstone through Agent Server

Start the server from `module-7/` with `langgraph dev`, then run this complete client in a separate Python process using the course environment. Set `LANGGRAPH_URL` if your API address differs. The capstone uses fixed sources, so the server graph can run without model or search API keys.

```python
import asyncio
import os
from uuid import uuid4

from langgraph_sdk import get_client


async def main():
    api_url = os.environ.get("LANGGRAPH_URL", "http://127.0.0.1:2024")
    client = get_client(url=api_url)
    user_id = f"course-reader-{uuid4()}"

    # Save an assistant configuration for the registered graph.
    assistant = await client.assistants.create(
        "research_brief", context={"user_id": user_id}
    )
    assistant_id = assistant["assistant_id"]

    # Seed the server's Store and create the first conversation.
    await client.store.put_item((user_id, "profile"), "reader", {"name": "Sam"})
    await client.store.put_item(
        (user_id, "instructions"), "brief", {"style": "compact"}
    )
    thread = (await client.threads.create())["thread_id"]

    # The initial run streams updates and stops at human review.
    async for event in client.runs.stream(
        thread,
        assistant_id,
        input={"messages": [{"role": "user", "content": "Plan a garden"}]},
        stream_mode="updates",
    ):
        if event.event == "updates":
            print("Update:", list(event.data))

    paused = await client.threads.get_state(thread)
    print("Pending:", paused["next"])

    # Submit the approval as a second run on that same thread.
    result = await client.runs.wait(
        thread,
        assistant_id,
        command={"resume": {"approved": True, "angles": ["cost"]}},
    )
    print(result["brief"])

    # A detached run on a second thread can use the same saved memories.
    second_thread = (await client.threads.create())["thread_id"]
    background = await client.runs.create(
        second_thread,
        assistant_id,
        input={"messages": [{"role": "user", "content": "Organize a seed swap"}]},
        multitask_strategy="enqueue",
    )
    await client.runs.join(second_thread, background["run_id"])
    second_state = await client.threads.get_state(second_thread)
    print("New thread:", second_state["values"]["messages"][-1]["content"])

    # Resolve the example's second review without creating another brief.
    await client.runs.wait(
        second_thread, assistant_id, command={"resume": {"approved": False}}
    )


if __name__ == "__main__":
    asyncio.run(main())
```

Selected example output:

```text
Update: ['load_preferences']
Pending: ['review']
# Plan a garden

- cost: Compare upfront costs. Set a monthly budget.
New thread: Sam, reviewing Organize a seed swap. Previous approved topic: Plan a garden.
```

The second thread illustrates background runs and shared memory. To exercise an actual queue collision, submit two runs to the **same** thread while the first run is still active, as shown in [double-texting.ipynb](double-texting.ipynb).

**Quick recall.** Deploy the graph once, configure assistants for different uses, keep conversation progress on a thread, and choose how new runs behave when a thread is busy.
