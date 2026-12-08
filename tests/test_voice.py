from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
import wave

from urllib.error import HTTPError

import pytest

from api.config import Settings, settings
from api.voice import (
    VoiceInputError,
    VoiceOutputError,
    clean_answer_for_speech,
    synthesize_speech,
    transcribe_audio,
)


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def read(self):
        return self.content


def _wav_bytes(sample_rate=22050, frames=4):
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\0\0" * frames)
    return buffer.getvalue()


def _configure_tts(monkeypatch, tmp_path):
    reference_text_path = tmp_path / "my_voice.txt"
    reference_text_path.write_text("A reference sentence.", encoding="utf-8")
    monkeypatch.setenv("TTS_REFERENCE_TEXT_PATH", str(reference_text_path))
    monkeypatch.setattr(
        "api.voice.settings",
        SimpleNamespace(
            tts_base_url="http://qwen-tts:8000",
            tts_timeout_seconds=settings.tts_timeout_seconds,
            tts_model_id="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            tts_reference_audio_path=Path("/app/data/my_voice.wav"),
            tts_reference_text_path=reference_text_path,
        ),
    )


def test_empty_audio_is_rejected_without_loading_a_model(monkeypatch):
    def unexpected_model_load():
        pytest.fail("Empty audio must be rejected before model initialization")

    monkeypatch.setattr("api.voice._whisper_model", unexpected_model_load)

    with pytest.raises(VoiceInputError, match="No audio was recorded"):
        transcribe_audio(b"")


def test_oversized_audio_is_rejected_before_model_loading(monkeypatch):
    monkeypatch.setattr(
        "api.voice.settings",
        replace(settings, max_voice_audio_bytes=3),
    )
    monkeypatch.setattr(
        "api.voice._whisper_model",
        lambda: pytest.fail("Oversized audio must be rejected before model loading"),
    )

    with pytest.raises(VoiceInputError, match="too large"):
        transcribe_audio(b"four")


def test_tts_endpoint_rejects_non_local_urls():
    with pytest.raises(ValueError, match="supported local HTTP endpoint"):
        Settings(tts_base_url="https://tts.example.test")


def test_answer_cleaner_preserves_words_and_removes_markdown():
    answer = (
        "## Experience\n\n"
        "- I built **a grounded assistant** with [LangGraph](https://example.test).\n"
        "Run `uv sync`."
    )

    assert clean_answer_for_speech(answer) == (
        "Experience I built a grounded assistant with LangGraph. Run uv sync."
    )


@pytest.mark.parametrize("answer", ["", "## "])
def test_synthesize_speech_rejects_empty_text_without_request(
    monkeypatch, tmp_path, answer
):
    _configure_tts(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "api.voice.urlopen",
        lambda *_args, **_kwargs: pytest.fail("Empty text must not make a request"),
    )

    with pytest.raises(VoiceOutputError, match="no answer text"):
        synthesize_speech(answer)


def test_synthesize_speech_posts_sglang_voice_clone_request(
    monkeypatch, tmp_path
):
    _configure_tts(monkeypatch, tmp_path)
    requests = []

    def fake_urlopen(request, timeout):
        requests.append((request, timeout))
        return FakeResponse(_wav_bytes(frames=3))

    monkeypatch.setattr("api.voice.urlopen", fake_urlopen)

    audio = synthesize_speech("## Answer **here**.")

    assert len(requests) == 1
    request, timeout = requests[0]
    assert request.full_url == "http://qwen-tts:8000/v1/audio/speech"
    assert request.get_method() == "POST"
    assert json.loads(request.data) == {
        "model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "input": "Answer here.",
        "voice": "default",
        "language": "English",
        "response_format": "wav",
        "references": [
            {
                "audio_path": "/app/data/my_voice.wav",
                "text": "A reference sentence.",
            }
        ],
    }
    assert timeout == settings.tts_timeout_seconds
    with wave.open(BytesIO(audio), "rb") as wav:
        assert wav.getnframes() == 3


def test_synthesize_speech_splits_long_answer_and_merges_wav(
    monkeypatch, tmp_path
):
    _configure_tts(monkeypatch, tmp_path)
    inputs = []

    def fake_urlopen(request, timeout):
        inputs.append(json.loads(request.data).get("input"))
        return FakeResponse(_wav_bytes(frames=2))

    monkeypatch.setattr("api.voice.urlopen", fake_urlopen)
    answer = "word " * 130

    audio = synthesize_speech(answer)

    assert len(inputs) == 2
    assert all(len(chunk) <= 600 for chunk in inputs)
    assert " ".join(inputs) == clean_answer_for_speech(answer)
    with wave.open(BytesIO(audio), "rb") as wav:
        assert wav.getnframes() == 4


@pytest.mark.parametrize("transcript", [None, ""])
def test_synthesize_speech_requires_reference_transcript(
    monkeypatch, tmp_path, transcript
):
    reference_text_path = tmp_path / "my_voice.txt"
    if transcript is not None:
        reference_text_path.write_text(transcript, encoding="utf-8")
    monkeypatch.setenv("TTS_REFERENCE_TEXT_PATH", str(reference_text_path))
    monkeypatch.setattr(
        "api.voice.settings",
        SimpleNamespace(
            tts_base_url="http://qwen-tts:8000",
            tts_timeout_seconds=settings.tts_timeout_seconds,
            tts_model_id="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            tts_reference_audio_path=Path("/app/data/my_voice.wav"),
            tts_reference_text_path=reference_text_path,
        ),
    )
    monkeypatch.setattr(
        "api.voice.urlopen",
        lambda *_args, **_kwargs: pytest.fail(
            "Missing reference text must not make a request"
        ),
    )

    with pytest.raises(VoiceOutputError, match="reference transcript"):
        synthesize_speech("Hello.")


def test_synthesize_speech_rejects_mismatched_wav_chunks(
    monkeypatch, tmp_path
):
    _configure_tts(monkeypatch, tmp_path)
    sample_rates = iter([22050, 24000])
    monkeypatch.setattr(
        "api.voice.urlopen",
        lambda *_args, **_kwargs: FakeResponse(
            _wav_bytes(sample_rate=next(sample_rates))
        ),
    )

    with pytest.raises(VoiceOutputError, match="inconsistent"):
        synthesize_speech("word " * 130)


@pytest.mark.parametrize("failure", ["http", "timeout", "invalid_wav"])
def test_synthesize_speech_reports_upstream_and_audio_errors(
    monkeypatch, tmp_path, failure
):
    _configure_tts(monkeypatch, tmp_path)

    def fake_urlopen(request, timeout):
        if failure == "http":
            raise HTTPError(request.full_url, 503, "unavailable", None, BytesIO())
        if failure == "timeout":
            raise TimeoutError("request timed out")
        return FakeResponse(b"not a wav file")

    monkeypatch.setattr("api.voice.urlopen", fake_urlopen)

    with pytest.raises(VoiceOutputError):
        synthesize_speech("Hello.")
