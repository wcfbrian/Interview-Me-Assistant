from dataclasses import replace

from src.backend.config import settings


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
