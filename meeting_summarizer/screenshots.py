from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Iterable

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

log = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff"}


class _ScreenshotHandler(FileSystemEventHandler):
    def __init__(self, captured: list[Path], lock: threading.Lock):
        self._captured = captured
        self._lock = lock

    def _maybe_record(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        path = Path(event.src_path)
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            return
        with self._lock:
            if path not in self._captured:
                self._captured.append(path)
                log.info("screenshot captured: %s", path)

    def on_created(self, event: FileSystemEvent) -> None:
        self._maybe_record(event)

    def on_moved(self, event: FileSystemEvent) -> None:
        # Some screenshot tools write to a tmp then rename.
        if event.is_directory:
            return
        path = Path(getattr(event, "dest_path", event.src_path))
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            return
        with self._lock:
            if path not in self._captured:
                self._captured.append(path)
                log.info("screenshot captured (moved): %s", path)


class ScreenshotWatcher:
    def __init__(self, watch_dirs: Iterable[Path]):
        self._watch_dirs = [Path(p) for p in watch_dirs]
        self._captured: list[Path] = []
        self._lock = threading.Lock()
        self._observer: Observer | None = None

    def start(self) -> None:
        if self._observer is not None:
            return
        handler = _ScreenshotHandler(self._captured, self._lock)
        obs = Observer()
        for d in self._watch_dirs:
            if d.exists():
                obs.schedule(handler, str(d), recursive=False)
                log.info("watching %s", d)
        obs.start()
        self._observer = obs

    def stop(self) -> list[Path]:
        if self._observer is not None:
            self._observer.stop()
            self._observer.join(timeout=3)
            self._observer = None
        with self._lock:
            return list(self._captured)
