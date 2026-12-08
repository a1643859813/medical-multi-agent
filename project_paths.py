"""Small helpers for paths that belong to this project checkout."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


def resolve_project_path(
    path: str | Path,
    *,
    project_root: str | Path = PROJECT_ROOT,
) -> Path:
    """Resolve a path relative to the repository, not the process CWD.

    Absolute paths remain absolute. This helper does not require the path to
    exist and does not impose path confinement; callers keep their existing
    validation rules.
    """

    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (Path(project_root).expanduser().resolve() / candidate).resolve()
