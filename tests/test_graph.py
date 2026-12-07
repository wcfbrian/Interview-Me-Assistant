from types import SimpleNamespace

from langchain_core.messages import HumanMessage

from api.graph import build_graph, greeting
from api.graph.resume import _profile_field_tool


def test_profile_field_tool_formats_all_fields_as_markdown():
    fields = {
        "name": "Name",
        "self_introduction": "Self Introduction",
        "working_background": "Working Background",
        "education": "Education",
        "skills": "Skills",
        "highlighted_project": "Highlighted Project",
    }
    profile = {
        field: f"{label} evidence\n\n- Detail" for field, label in fields.items()
    }
    runtime = SimpleNamespace(context=profile)

    for field, label in fields.items():
        assert _profile_field_tool(field, runtime) == (
            f"## {label}\n**Source:** `resume:{field}`\n\n{profile[field]}"
        )


def test_greeting_handles_common_greeting_patterns():
    salutation = greeting({"messages": [HumanMessage(content="Good morning!")]})
    check_in = greeting({"messages": [HumanMessage(content="How are you?")]})

    assert salutation["messages"][0].content == "Hello. Thank you for interviewing me"
    assert check_in["messages"][0].content == "I am fine. Thank you for asking."


def test_graph_contains_only_request_level_nodes():
    graph = build_graph()
    assert set(graph.nodes) == {
        "__start__",
        "main_agent",
        "greeting",
        "refuse_to_answer",
    }
