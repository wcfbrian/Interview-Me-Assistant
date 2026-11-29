"""Build runtime candidate artifacts from resume and GitHub source inputs."""

import argparse
from pathlib import Path

from src.backend.config import settings
from .ingest_project import (
    get_project_bm25,
    get_project_vector_store,
    load_projects,
    pipeline,
)
from .ingest_resume import (
    CandidateProfile,
    extract_profile,
    extract_resume_text,
)


def ingest(input_resume: Path, data_dir: Path, regenerate_json: bool = False) -> None:
    """Build processed profile and project indexes from raw source artifacts."""
    profile_path = data_dir / "processed" / settings.profile_filename
    projects_path = data_dir / "raw" / "projects" / settings.projects_filename

    profile_path.parent.mkdir(parents=True, exist_ok=True)
    projects_path.parent.mkdir(parents=True, exist_ok=True)

    if regenerate_json or not profile_path.exists():
        profile = extract_profile(extract_resume_text(input_resume))
        profile_path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")

    if regenerate_json or not projects_path.exists():
        if not settings.github_username:
            raise ValueError(
                f"{projects_path} does not exist and GITHUB_USERNAME is not configured"
            )
        pipeline(
            settings.github_username,
            projects_path,
            regenerate_json=True,
            **_index_paths_for(data_dir),
        )
    else:
        pipeline(
            settings.github_username,
            projects_path,
            regenerate_json=False,
            **_index_paths_for(data_dir),
        )


def _index_paths_for(data_dir: Path) -> dict[str, Path]:
    if data_dir == settings.data_dir:
        return {}
    project_data_dir = data_dir / "processed" / "projects"
    return {
        "chroma_dir": project_data_dir / "chroma",
        "bm25_index_path": project_data_dir / settings.project_bm25_index_filename,
    }


def main() -> None:
    """Run ingestion from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-resume", type=Path, default=settings.resume_path)
    parser.add_argument(
        "--data-dir",
        "--output-dir",
        dest="data_dir",
        type=Path,
        default=settings.data_dir,
        help="root directory for raw inputs and processed artifacts",
    )
    parser.add_argument(
        "--regenerate-json",
        "--regenerate",
        dest="regenerate_json",
        action="store_true",
        help="regenerate profile.json and projects.json from their source inputs",
    )
    args = parser.parse_args()
    ingest(args.input_resume, args.data_dir, regenerate_json=args.regenerate_json)
    project_path = args.data_dir / "raw" / "projects" / settings.projects_filename
    print(
        f"Extracted profile and indexed "
        f"{len(load_projects(project_path))} projects under {args.data_dir}"
    )
    print(f"Profile fields: {', '.join(CandidateProfile.model_fields)}")


__all__ = [
    "CandidateProfile",
    "extract_profile",
    "extract_resume_text",
    "get_project_bm25",
    "get_project_vector_store",
    "ingest",
    "load_projects",
    "main",
    "pipeline",
]