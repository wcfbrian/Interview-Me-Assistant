import importlib
import json
from contextlib import nullcontext
from dataclasses import replace

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
import pytest

import src.backend.voice as voice
from src.backend.voice import VoiceInputError, VoiceOutputError


class FakeGraph:
    def __init__(self, events):
        self.events = events
        self.requests = []
        self.options = []

    async def astream(self, state, **kwargs):
        self.requests.append(state)
        self.options.append(kwargs)
        for event in self.events:
            if isinstance(event, Exception):
                raise event
            yield event


def _sse_events(response):
    events = []
    for block in response.text.strip().split("\n\n"):
        lines = block.splitlines()
        events.append(
            (
                lines[0].removeprefix("event: "),
                json.loads(lines[1].removeprefix("data: ")),
            )
        )
    return events


@pytest.fixture
def api_module(monkeypatch):
    api = importlib.import_module("src.backend.api")
    graph = FakeGraph(
        [
            ("custom", "Hello "),
            ("custom", "there."),
            (
                "updates",
                {"main_agent": {"messages": [AIMessage(content="Hello there.")]}},
            ),
        ]
    )
    monkeypatch.setattr(api, "validate_data_artifacts", lambda *_: None)
    monkeypatch.setattr(api, "build_graph", lambda: graph)
    monkeypatch.setattr(api, "transcribe_audio", lambda _: "my project experience")
    monkeypatch.setattr(api, "synthesize_speech", lambda _: b"RIFF\x00\x00\x00\x00WAVE")
    return api, graph


def test_healthz_returns_ok_after_lifespan(api_module):
    api, _ = api_module

    with TestClient(api.app) as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_stream_emits_tokens_and_completion(api_module):
    api, graph = api_module

    with TestClient(api.app) as client:
        response = client.post(
            "/chat/stream",
            json={
                "mode": "Text",
                "messages": [{"role": "user", "content": "Tell me about a project"}],
            },
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert _sse_events(response) == [
        ("token", {"text": "Hello "}),
        ("token", {"text": "there."}),
        ("complete", {"content": "Hello there."}),
    ]
    assert graph.requests == [
        {"messages": [HumanMessage(content="Tell me about a project")]}
    ]
    assert graph.options[0]["config"] is None


def test_voice_chat_disables_graph_callbacks(api_module, monkeypatch):
    api, graph = api_module
    tracing_modes = []

    def fake_tracing_context(*, enabled):
        tracing_modes.append(enabled)
        return nullcontext()

    monkeypatch.setattr(api, "tracing_context", fake_tracing_context)

    with TestClient(api.app) as client:
        response = client.post(
            "/chat/stream",
            json={
                "mode": "Voice",
                "messages": [{"role": "user", "content": "Tell me about a project"}],
            },
        )

    assert response.status_code == 200
    assert graph.options[0]["config"] == {"callbacks": []}
    assert tracing_modes == [False]


def test_chat_stream_uses_final_message_when_no_custom_chunks(api_module, monkeypatch):
    api, _ = api_module
    graph = FakeGraph(
        [
            (
                "updates",
                {"greeting": {"messages": [AIMessage(content="Hello. Welcome.")]}}
            )
        ]
    )
    monkeypatch.setattr(api, "build_graph", lambda: graph)

    with TestClient(api.app) as client:
        response = client.post(
            "/chat/stream",
            json={
                "mode": "Text",
                "messages": [{"role": "user", "content": "hello"}],
            },
        )

    assert _sse_events(response) == [("complete", {"content": "Hello. Welcome."})]


def test_chat_stream_exposes_graph_failure_as_error_event(api_module, monkeypatch):
    api, _ = api_module
    graph = FakeGraph([("custom", "Partial"), RuntimeError("model unavailable")])
    monkeypatch.setattr(api, "build_graph", lambda: graph)

    with TestClient(api.app) as client:
        response = client.post(
            "/chat/stream",
            json={
                "mode": "Text",
                "messages": [{"role": "user", "content": "Tell me about a project"}],
            },
        )

    assert _sse_events(response) == [
        ("token", {"text": "Partial"}),
        (
            "error",
            {
                "message": (
                    "The assistant could not complete this response. Please try again."
                )
            },
        ),
    ]


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [
            {"role": "user", "content": "Tell me about projects"},
            {"role": "assistant", "content": "A grounded answer."},
        ],
    ],
)
def test_chat_rejects_empty_or_non_user_ending_history(api_module, messages):
    api, graph = api_module

    with TestClient(api.app) as client:
        response = client.post(
            "/chat/stream",
            json={"mode": "Text", "messages": messages},
        )

    assert response.status_code == 422
    assert graph.requests == []


def test_transcribe_returns_transcript_and_reports_input_error(api_module, monkeypatch):
    api, _ = api_module

    with TestClient(api.app) as client:
        response = client.post(
            "/voice/transcribe",
            files={"audio": ("recording.wav", b"audio bytes", "audio/wav")},
        )
        assert response.status_code == 200
        assert response.json() == {"transcript": "my project experience"}

        monkeypatch.setattr(
            api,
            "transcribe_audio",
            lambda _: (_ for _ in ()).throw(VoiceInputError("Please record again.")),
        )
        failed_response = client.post(
            "/voice/transcribe",
            files={"audio": ("recording.wav", b"audio bytes", "audio/wav")},
        )

    assert failed_response.status_code == 400
    assert failed_response.json() == {"detail": "Please record again."}


def test_transcribe_rejects_audio_over_configured_limit(api_module, monkeypatch):
    api, _ = api_module
    small_limit = 4
    monkeypatch.setattr(
        api,
        "settings",
        replace(api.settings, max_voice_audio_bytes=small_limit),
    )
    monkeypatch.setattr(
        voice,
        "settings",
        replace(voice.settings, max_voice_audio_bytes=small_limit),
    )
    monkeypatch.setattr(api, "transcribe_audio", voice.transcribe_audio)
    monkeypatch.setattr(
        voice,
        "_whisper_model",
        lambda: pytest.fail("oversized input must not load the transcription model"),
    )

    with TestClient(api.app) as client:
        response = client.post(
            "/voice/transcribe",
            files={"audio": ("recording.wav", b"12345", "audio/wav")},
        )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "This recording is too large to process. Please record a shorter clip."
    }


def test_synthesize_returns_wav_and_reports_output_error(api_module, monkeypatch):
    api, _ = api_module

    with TestClient(api.app) as client:
        response = client.post("/voice/synthesize", json={"text": "Hello there."})
        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/wav"
        assert response.content == b"RIFF\x00\x00\x00\x00WAVE"

        monkeypatch.setattr(
            api,
            "synthesize_speech",
            lambda _: (_ for _ in ()).throw(VoiceOutputError("Try again later.")),
        )
        failed_response = client.post(
            "/voice/synthesize",
            json={"text": "Hello there."},
        )

    assert failed_response.status_code == 503
    assert failed_response.json() == {"detail": "Try again later."}
