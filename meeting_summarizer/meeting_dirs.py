from __future__ import annotations

from pathlib import Path
from typing import Iterable


def iter_meeting_dirs(root: Path) -> Iterable[Path]:
    """Yield finalized meeting folders under either flat or client-nested roots."""
    if not root.exists():
        return
    for path in sorted({p.parent for p in root.rglob("meta.json") if p.is_file()}):
        yield path
