from dataclasses import replace

from api.config import settings


def test_settings_separate_raw_and_processed_data_paths(monkeypatch, tmp_path):
    monkeypatch.delenv("RESUME_PATH", raising=False)
    configured = replace(
        settings,
        data_dir=tmp_path,
        chroma_dir=tmp_path / "processed" / "projects" / "chroma",
    )

    assert configured.resume_path == tmp_path / "raw" / "resume" / "resume.pdf"
    assert configured.project_path == tmp_path / "raw" / "projects" / "projects.json"
    assert configured.profile_path == tmp_path / "processed" / "profile.json"
    assert (
        configured.project_bm25_index_path
        == tmp_path / "processed" / "projects" / "projects.bm25.pkl"
    )
    assert configured.chroma_dir == tmp_path / "processed" / "projects" / "chroma"


def test_tts_reference_text_path_uses_voice_data_path_and_supports_override(
    monkeypatch, tmp_path
):
    monkeypatch.delenv("TTS_REFERENCE_TEXT_PATH", raising=False)
    configured = replace(settings, data_dir=tmp_path)

    assert configured.tts_reference_text_path == (
        tmp_path / "raw" / "voice" / "my_voice.txt"
    )

    override = tmp_path / "custom-voice.txt"
    monkeypatch.setenv("TTS_REFERENCE_TEXT_PATH", str(override))

    assert configured.tts_reference_text_path == override


def test_tts_model_and_reference_audio_path_can_be_configured(tmp_path):
    reference_audio = tmp_path / "voice.wav"
    configured = replace(
        settings,
        tts_model_id="Qwen/custom-tts",
        tts_reference_audio_path=reference_audio,
    )

    assert configured.tts_model_id == "Qwen/custom-tts"
    assert configured.tts_reference_audio_path == reference_audio
