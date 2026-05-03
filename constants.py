"""Repository-wide path constants."""

from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = REPO_ROOT / "data"
