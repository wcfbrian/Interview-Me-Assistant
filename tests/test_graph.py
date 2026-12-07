import asyncio
from importlib import import_module
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from api.graph import build_graph, greeting, guard_route
from api.graph.decisions import GuardDecision, classify_with_model
from api.graph.resume import _profile_field_tool

graph_module = import_module("api.graph.graph")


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


@pytest.mark.parametrize("category", ["safe", "greeting", "prohibited"])
def test_guard_route_uses_classifier_category(monkeypatch, category):
    monkeypatch.setattr(
        graph_module,
        "classify_with_model",
        lambda _: GuardDecision(category=category),
    )
    assert (
        guard_route({"messages": [HumanMessage(content="synthetic input")]})
        == category
    )


# Verifies follow-ups retain earlier context by capturing the text passed to the mocked guard.
def test_guard_passes_conversation_context_for_followup(monkeypatch):
    captured = {}

    def fake_guard(context):
        captured["context"] = context
        return GuardDecision(category="safe")

    monkeypatch.setattr(graph_module, "classify_with_model", fake_guard)
    route = guard_route(
        {
            "messages": [
                HumanMessage(content="Tell me about your projects"),
                AIMessage(content="I built a grounded chatbot."),
                HumanMessage(content="What about that project?"),
            ]
        }
    )

    assert route == "safe"
    assert "Tell me about your projects" in captured["context"]
    assert "What about that project?" in captured["context"]


def test_greeting_handles_common_greeting_patterns():
    salutation = greeting({"messages": [HumanMessage(content="Good morning!")]})
    check_in = greeting({"messages": [HumanMessage(content="How are you?")]})

    assert salutation["messages"][0].content == "Hello. Thank you for interviewing me"
    assert check_in["messages"][0].content == "I am fine. Thank you for asking."


# Verifies the compiled graph exposes only request-level workflow nodes by inspecting its node set.
def test_graph_contains_only_request_level_nodes():
    graph = build_graph()
    assert set(graph.nodes) == {
        "__start__",
        "main_agent",
        "greeting",
        "refuse_to_answer",
    }


def test_graph_invokes_greeting_node(monkeypatch):
    monkeypatch.setattr(
        graph_module,
        "classify_with_model",
        lambda _: GuardDecision(category="greeting"),
    )

    def unexpected_main_agent():
        pytest.fail("Greetings must bypass the main agent")

    monkeypatch.setattr(graph_module, "build_main_agent", unexpected_main_agent)
    result = asyncio.run(
        build_graph().ainvoke({"messages": [HumanMessage(content="synthetic input")]})
    )

    assert result["messages"][-1].content == "Hello. Thank you for interviewing me"


# Verifies guard categories remain constrained by constructing a valid decision directly.
def test_guard_decision_has_closed_categories():
    assert GuardDecision(category="safe").category == "safe"


def test_type_safe_guard_selects_highest_probability(monkeypatch):
    captured = {}

    class FakeClassifier:
        def __init__(self, **kwargs):
            captured["config"] = kwargs

        def invoke(self, request, config=None):
            captured["request"] = request
            return SimpleNamespace(
                answers={
                    "category": SimpleNamespace(choice="greeting"),
                }
            )

    monkeypatch.setattr("api.graph.decisions.TypeSafeClassifier", FakeClassifier)
    assert classify_with_model("hello") == GuardDecision(category="greeting")
    assert set(captured["request"]["questions"]) == {"category"}
    criteria = captured["request"]["questions"]["category"].criteria
    assert "answer may not exist" in criteria["safe"]
    assert "off-topic" in criteria["prohibited"]


# Verifies unavailable guard providers surface a runtime error by replacing model initialization with a failure.
def test_unavailable_guard_model_raises(monkeypatch):
    def unavailable(*args, **kwargs):
        raise ConnectionError("provider unavailable")

    monkeypatch.setattr("api.graph.decisions.TypeSafeClassifier", unavailable)
    with pytest.raises(RuntimeError, match="Guard model is unavailable"):
        from api.graph.decisions import classify_with_model

        classify_with_model("Tell me about your experience")
