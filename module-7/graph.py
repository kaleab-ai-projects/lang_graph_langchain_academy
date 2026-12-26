import json
import operator
from typing import Annotated, Literal

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from langgraph.types import Overwrite, Send, interrupt
from typing_extensions import TypedDict


class Reader(TypedDict):
    user_id: str


class InterviewState(TypedDict):
    topic: str
    angle: str
    notes: Annotated[list[str], operator.add]
    sections: Annotated[list[dict[str, str]], operator.add]


class InterviewOutput(TypedDict):
    sections: list[dict[str, str]]


class BriefState(MessagesState):
    topic: str
    angles: list[str]
    style: str
    decision: Literal["approve", "reject"]
    sections: Annotated[list[dict[str, str]], operator.add]
    brief: str


@tool
def find_angles() -> list[str]:
    """Return two practice research angles."""
    return ["cost", "operations"]


def assistant(state: BriefState):
    latest = state["messages"][-1]
    if isinstance(latest, ToolMessage):
        return {
            "angles": json.loads(latest.content),
            "messages": [AIMessage(content="The angles are ready for review.")],
        }
    if not isinstance(latest.content, str) or not latest.content.strip():
        raise ValueError("Send a text message containing the research topic.")
    return {
        "topic": latest.content.strip(),
        "angles": [],
        "sections": Overwrite([]),
        "brief": "",
        "messages": [AIMessage(content="", tool_calls=[
            {"name": "find_angles", "args": {}, "id": f"angles-{latest.id}"}
        ])],
    }


def load_preferences(state: BriefState, runtime: Runtime[Reader]):
    store = runtime.store
    assert store is not None
    user_id = runtime.context["user_id"]
    profile = store.get((user_id, "profile"), "reader")
    instructions = store.get((user_id, "instructions"), "brief")
    style = instructions.value["style"] if instructions else "standard"
    proposal = store.get((user_id, "brief_status"), "last-approved")
    # Only the profile and instructions affect this run's output.
    previous = f" Previous approved topic: {proposal.value['topic']}." if proposal else ""
    name = profile.value["name"] if profile else "Reader"
    return {
        "style": style,
        "messages": [AIMessage(content=f"{name}, reviewing {state['topic']}.{previous}")],
    }


def review(state: BriefState):
    proposal = state["angles"]
    response = interrupt({
        "topic": state["topic"],
        "proposed_angles": proposal,
        "example_response": {"approved": True, "angles": proposal},
    })
    if isinstance(response, dict) and response.get("approved") is True:
        angles = response.get("angles", proposal)
        if isinstance(angles, list) and angles and all(
            isinstance(angle, str) and angle in proposal for angle in angles
        ):
            return {"decision": "approve", "angles": list(dict.fromkeys(angles))}
    return {"decision": "reject", "messages": [AIMessage(content="Brief cancelled.")]}


def dispatch(state: BriefState) -> list[Send] | Literal["__end__"]:
    if state["decision"] == "reject":
        return END
    return [
        Send("conduct_interview", {"topic": state["topic"], "angle": angle})
        for angle in state["angles"]
    ]


FIXTURES = {
    "cost": ("Compare upfront costs.", "Set a monthly budget."),
    "operations": ("Start with a small trial.", "Assign an owner for follow-up."),
}


def read_reference(state: InterviewState):
    return {"notes": [FIXTURES[state["angle"]][0]]}


def ask_practitioner(state: InterviewState):
    return {"notes": [FIXTURES[state["angle"]][1]]}


def write_section(state: InterviewState):
    return {"sections": [{
        "angle": state["angle"],
        "text": " ".join(sorted(state["notes"])),
    }]}


interview = StateGraph(InterviewState, output_schema=InterviewOutput)
interview.add_node("read_reference", read_reference)
interview.add_node("ask_practitioner", ask_practitioner)
interview.add_node("write_section", write_section)
interview.add_edge(START, "read_reference")
interview.add_edge(START, "ask_practitioner")
interview.add_edge(["read_reference", "ask_practitioner"], "write_section")
interview.add_edge("write_section", END)


def assemble(state: BriefState):
    sections = sorted(state["sections"], key=lambda section: section["angle"])
    if state["style"] == "compact":
        body = "\n".join(f"- {item['angle']}: {item['text']}" for item in sections)
    else:
        body = "\n\n".join(f"## {item['angle'].title()}\n\n{item['text']}" for item in sections)
    brief = f"# {state['topic']}\n\n{body}"
    return {"brief": brief, "messages": [AIMessage(content=brief)]}


def save_memory(state: BriefState, runtime: Runtime[Reader]):
    store = runtime.store
    assert store is not None
    user_id = runtime.context["user_id"]
    record = {"topic": state["topic"], "angles": state["angles"]}
    collection = (user_id, "briefs")
    source = next(message for message in reversed(state["messages"]) if message.type == "human")
    # Stable keys allow node retries to update the same record.
    store.put(collection, f"request:{source.id}", record)
    store.put((user_id, "brief_status"), "last-approved", record)
    return {}


def build_graph():
    builder = StateGraph(BriefState, context_schema=Reader)
    builder.add_node("assistant", assistant)
    builder.add_node("tools", ToolNode([find_angles]))
    builder.add_node("load_preferences", load_preferences)
    builder.add_node("review", review)
    builder.add_node("conduct_interview", interview.compile())
    builder.add_node("assemble", assemble)
    builder.add_node("save_memory", save_memory)
    builder.add_edge(START, "assistant")
    builder.add_conditional_edges("assistant", tools_condition, {
        "tools": "tools", END: "load_preferences",
    })
    builder.add_edge("tools", "assistant")
    builder.add_edge("load_preferences", "review")
    builder.add_conditional_edges("review", dispatch, ["conduct_interview", END])
    builder.add_edge("conduct_interview", "assemble")
    builder.add_edge("assemble", "save_memory")
    builder.add_edge("save_memory", END)
    return builder


# Agent Server supplies the checkpointer and store for this export.
graph = build_graph().compile()
