# ============================================================
#  LangGraph ReAct Agent — Math + Conversation
#  Tools : add · subtract · multiply
#  Model : GPT-4o  (via ChatOpenAI)
# ============================================================

from typing import Annotated, Sequence, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

load_dotenv()


# ── 1. State ─────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


# ── 2. Tools ─────────────────────────────────────────────────

@tool
def add(a: int, b: int) -> int:
    """Add two numbers together."""
    return a + b


@tool
def subtract(a: int, b: int) -> int:
    """Subtract b from a."""
    return a - b


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers together."""
    return a * b


TOOLS = [add, subtract, multiply]

# ── 3. Model ─────────────────────────────────────────────────

SYSTEM_PROMPT = SystemMessage(
    content="You are a helpful AI assistant. Answer every query to the best of your ability."
)

llm = ChatOpenAI(model="gpt-4o", temperature=0).bind_tools(TOOLS)


# ── 4. Nodes ─────────────────────────────────────────────────

def call_model(state: AgentState) -> AgentState:
    """Invoke the LLM with the current conversation history."""
    response = llm.invoke([SYSTEM_PROMPT] + list(state["messages"]))
    return {"messages": [response]}


def should_continue(state: AgentState) -> str:
    """Route to tools if the model wants to call one, otherwise end."""
    last_message = state["messages"][-1]
    return "continue" if last_message.tool_calls else "end"


# ── 5. Graph ─────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(tools=TOOLS))

    graph.set_entry_point("agent")

    graph.add_conditional_edges(
        "agent",
        should_continue,
        {
            "continue": "tools",
            "end": END,
        },
    )
    graph.add_edge("tools", "agent")

    return graph.compile()


app = build_graph()
# app.get_graph().draw_mermaid_png(output_file_path="langgraph-react.png")


# ── 6. Streaming helper ───────────────────────────────────────

def stream_response(user_input: str) -> None:
    """Stream and pretty-print every graph step for a given user message."""
    inputs = {"messages": [("user", user_input)]}

    for step in app.stream(inputs, stream_mode="values"):
        last = step["messages"][-1]
        if isinstance(last, tuple):
            print(last)
        else:
            last.pretty_print()


# ── 7. Entry point ───────────────────────────────────────────

if __name__ == "__main__":
    query = (
        "Tell me a joke and then "
        "Add 40 + 12, multiply the result by 6, then subtract 10."
    )
    stream_response(query)