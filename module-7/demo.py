from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from graph import build_graph


def main():
    store = InMemoryStore()
    user_id = "reader-1"
    store.put((user_id, "profile"), "reader", {"name": "Sam"})
    store.put((user_id, "instructions"), "brief", {"style": "compact"})
    graph = build_graph().compile(checkpointer=InMemorySaver(), store=store)
    reader = {"user_id": user_id}
    thread = {"configurable": {"thread_id": "first-brief"}}

    for update in graph.stream(
        {"messages": [("human", "Planning a community garden")]},
        thread,
        context=reader,
        stream_mode="updates",
    ):
        print("Event:", next(iter(update)))
        if "__interrupt__" in update:
            print("Review:", update["__interrupt__"][0].value)

    result = graph.invoke(
        Command(resume={"approved": True, "angles": ["cost", "operations"]}),
        thread,
        context=reader,
    )
    print(result["brief"])
    print("Checkpoint history:", [snapshot.next for snapshot in graph.get_state_history(thread)])

    second = {"configurable": {"thread_id": "second-brief"}}
    result = graph.invoke(
        {"messages": [("human", "Organizing a seed swap")]},
        second,
        context=reader,
    )
    print("Cross-thread recall:", result["messages"][-1].content)


if __name__ == "__main__":
    main()
