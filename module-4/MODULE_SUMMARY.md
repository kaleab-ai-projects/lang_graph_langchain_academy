# Module 4 · Parallelization and subgraphs

Think of a newsroom. Two reporters can check separate sources at the same time. An editor waits for their notes before writing. On a bigger story, each reporter runs an entire interview, and the number of interviews depends on the story.

## 1. Fixed fan-out and fan-in

In [the parallelization lesson](parallelization.ipynb), the graph sends the same question to web search and Wikipedia. Each branch returns its own contribution to `context`. The list reducer from [Module 2](../module-2/MODULE_SUMMARY.md) combines the contributions.

```mermaid
flowchart LR
    Q[Question] --> W[Search web]
    Q --> P[Search Wikipedia]
    W --> A[Generate answer]
    P --> A
```

```python
context: Annotated[list[str], operator.add]

builder.add_edge(START, "search_web")
builder.add_edge(START, "search_wikipedia")
builder.add_edge(["search_web", "search_wikipedia"], "generate_answer")
```

Illustrative state at the join:

```python
{
    "question": "How do community gardens get started?",
    "context": ["Web search notes", "Wikipedia notes"],
}
```

Nodes scheduled together run within the same graph step. The downstream step sees their combined updates. The list of upstream node names makes the join explicit and is especially useful when one branch has extra steps. If ordering matters for the output, attach a key such as `angle` and sort after merging. Avoid using arrival order as a ranking signal.

### What happens when the branches have different lengths?

LangGraph groups ready nodes into **supersteps**. Each node in a superstep reads the state available at its start. The graph applies their updates before opening the next superstep. That is why the Wikipedia node can't read the web node's new results while both are running.

```mermaid
flowchart LR
    S([Start]) --> W[Web search]
    S --> P[Wikipedia search]
    W --> V[Verify web sources]
    V --> J[Write answer]
    P --> J
```

Express the join with `builder.add_edge(["verify_web_sources", "search_wikipedia"], "generate_answer")`. The search nodes run in the first step. Verification runs in the second, and answer generation runs in the third. If you add separate incoming edges in this uneven graph, the shorter path can trigger the downstream node before verification completes.

**Concurrent writes.** If both search nodes write a scalar `context` with the default replacement behavior, LangGraph raises `InvalidUpdateError`. With a list reducer, each returns only its own new items.

```python
# Each branch contributes a new list fragment.
return {"context": [{"source": "web", "text": "Compare upfront costs."}]}
```

The parallelization notebook also demonstrates a reducer that sorts the combined list after every merge. Sorting once at the join works well when only the final presentation requires a stable order.

## 2. Subgraphs and state boundaries

The [subgraph lesson](sub-graph.ipynb) divides log analysis into failure analysis and question summarization. Each child graph has its own steps and state. The parent can register a compiled child directly when the relevant state keys are shared. A wrapper can translate inputs or outputs when the schemas differ.

```python
parent.add_node("failure_analysis", failure_builder.compile())
```

Illustrative result from a child:

```python
{"failure_summary": "Two requests timed out."}
```

Think about the child's output schema when several children run together. Return the fields the parent needs. Every field written concurrently needs an appropriate reducer. See the [capstone's interview state](../module-7/graph.py) for a child that exposes only `sections`.

### What the log-analysis lesson shares

| Key | Who uses it | Merge rule in the parent |
| --- | --- | --- |
| `cleaned_logs` | The parent cleans input and both children read it. | One writer. The child output schemas exclude it. |
| `fa_summary` | Failure analysis writes its summary. | One writer. |
| `report` | Question summarization writes its report. | One writer. |
| `processed_logs` | Both children report the IDs they processed. | A list reducer combines the two lists. |

A **shared key** is a channel available on both sides of the boundary. A **private child field** such as `failures` can be used internally and excluded from the child's output schema. If you instead name a result `section` inside the child and `sections` in the parent, register a wrapper node that returns `{"sections": [child_result["section"]]}`.

## 3. Dynamic map-reduce with Send

In the [joke lesson](map-reduce.ipynb), one node generates subjects. The router creates one `Send` per subject, giving each call its own input. The workers generate jokes in parallel. A reducer collects them, then the selection node picks one.

```python
def continue_to_jokes(state):
    return [Send("generate_joke", {"subject": subject}) for subject in state["subjects"]]
```

```text
Subjects: ["bicycles", "coffee"]
Worker inputs: {"subject": "bicycles"}, {"subject": "coffee"}
Collected state: {"jokes": ["Bicycle joke ...", "Coffee joke ..."]}
Reduce step: choose one joke from the collected list
```

The reducer merges values into state. The selection node performs a separate operation on the completed list.

An ordinary conditional edge returning `"generate_joke"` schedules that node with the graph state. Each `Send("generate_joke", {"subject": subject})` supplies an explicit input for one worker. Returning three sends schedules three worker instances, even though they all refer to the same node name.

Handle the zero-item case deliberately. If an empty plan should still produce a report, the router can return the report node's name directly. If it should end, return `END`.

## 4. How the research assistant combines these patterns

The [Studio graph](studio/research_assistant.py) proposes analyst personas, pauses for feedback, and uses `Send` to launch one interview subgraph per approved analyst. Each interview asks an analyst question, searches two sources in parallel, and generates an expert answer. A `SearchQuery` schema gives each search node an explicit string field. The prompt targets the latest question and uses earlier messages to resolve context.

```text
Before ask_question: [opener, first question, first expert answer]
Returned update:    {"messages": [AIMessage(content="How would that work in practice?")]}
After ask_question: [opener, first question, first expert answer, follow-up]
After one interview: {"sections": ["Cost findings ..."]}
After parent merge:  {"sections": ["Cost findings ...", "Operations findings ..."]}
```

The interview router counts messages named `expert`. Its default limit is two expert answers. It also checks whether the analyst used its closing phrase. That check runs after the answer node, so a closing message can still pass through search and answer first. The interview saves a transcript, and `write_section` currently builds its prompt from the retrieved context.

In the parent, the report, introduction, and conclusion nodes run after the interview step has collected all sections. `finalize_report` waits for all three pieces, assembles Markdown, and places the sources at the end.

Here is how to read one analyst's path in the [research-assistant notebook](research-assistant.ipynb).

1. **Plan.** Structured output generates analyst personas. If human feedback requests a change, the graph loops back to analyst creation.
2. **Start an interview.** `Send` supplies one analyst and a seed message about the topic. The question node reads that interview's message history and returns one new `AIMessage`. The expert answer node later appends a separate `AIMessage` named `expert`.
3. **Gather evidence.** Web and Wikipedia branches each derive a search query from the interview and append source material. The expert receives the accumulated evidence. The two branches may return different sources for the same question.
4. **Hand off one section.** The child writes `{"sections": [section.content]}`. Its list has one item. The parent receives one such list per interview and concatenates them.
5. **Write and assemble.** Report, introduction, and conclusion are sibling nodes in the parent. Each runs after the sections are available. The final join combines their outputs with ordinary Python string operations.

```mermaid
flowchart LR
    A[Generate analysts] --> H{Human approval}
    H -->|Revise| A
    H -->|Approve| I[One interview per analyst]
    I --> S[Collect sections]
    S --> R[Report body]
    S --> N[Introduction]
    S --> C[Conclusion]
    R --> F[Finalize Markdown]
    N --> F
    C --> F
```

## 5. Studio and the SDK use the same hosted graph

Run `langgraph dev` from [studio](studio/langgraph.json) and select a registered graph such as `parallelization`. The notebook SDK example can also submit `{"question": "..."}` to the server URL printed by the CLI. With `stream_mode="values"`, the client receives state snapshots and can print the answer once it appears. See [Module 3](../module-3/MODULE_SUMMARY.md) for streaming modes and [Module 6](../module-6/MODULE_SUMMARY.md) for runs and threads.

## Complete example · Parallel research with a nested join

Paste this into a Python file or one notebook cell in the course environment. The fixed notes make both levels of parallelism easy to inspect without API keys. Try adding a third angle to see the same child graph run one more time.

```python
from operator import add
from typing import Annotated

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from typing_extensions import TypedDict


class InterviewState(TypedDict):
    angle: str
    notes: Annotated[list[str], add]
    sections: list[str]


class InterviewOutput(TypedDict):
    sections: list[str]


def search_web(state: InterviewState):
    return {"notes": [f"{state['angle']} web evidence"]}


def verify_web(state: InterviewState):
    # This node runs one step later than the initial source searches.
    return {"notes": [f"{state['angle']} web evidence verified"]}


def search_wiki(state: InterviewState):
    return {"notes": [f"{state['angle']} wiki evidence"]}


def write_section(state: InterviewState):
    # Sort when displaying so output does not depend on merge order.
    evidence = "; ".join(sorted(state["notes"]))
    return {"sections": [f"{state['angle']}: {evidence}"]}


interview = StateGraph(InterviewState, output_schema=InterviewOutput)
interview.add_node("web", search_web)
interview.add_node("verify", verify_web)
interview.add_node("wiki", search_wiki)
interview.add_node("section", write_section)
interview.add_edge(START, "web")
interview.add_edge(START, "wiki")
interview.add_edge("web", "verify")
interview.add_edge(["verify", "wiki"], "section")  # Wait for both branches.
interview.add_edge("section", END)


class ReportState(TypedDict):
    angles: list[str]
    sections: Annotated[list[str], add]
    report: str


def dispatch(state: ReportState):
    # Every Send starts the same subgraph with its own angle.
    return [
        Send("interview", {"angle": angle})
        for angle in state["angles"]
    ] or "assemble"


def assemble(state: ReportState):
    # At this point, all of the child sections have been merged.
    sections = sorted(state.get("sections", []))
    return {"report": "\n".join(sections) or "No angles selected."}


parent = StateGraph(ReportState)
parent.add_node("interview", interview.compile())
parent.add_node("assemble", assemble)
parent.add_conditional_edges(START, dispatch, ["interview", "assemble"])
parent.add_edge("interview", "assemble")
parent.add_edge("assemble", END)

graph = parent.compile()
print(graph.invoke({"angles": ["operations", "cost"]})["report"])
```

```text
cost: cost web evidence; cost web evidence verified; cost wiki evidence
operations: operations web evidence; operations web evidence verified; operations wiki evidence
```

Try `graph.invoke({"angles": []})` to see the explicit zero-worker path. To observe both levels of execution, call `graph.stream(..., stream_mode="updates", subgraphs=True)` with the same input.

**Quick recall.** Fixed branches come from edges. Dynamic branches come from `Send`. Reducers merge concurrent writes, and joins determine when downstream work starts.
