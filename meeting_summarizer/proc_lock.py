"""Cross-process lock around the heavy post-recording pipeline.

Two pipelines at once (two recordings stopped back to back, or the daemon plus a
manual `process FILE`) would each load the speech and LLM models and run out of
memory. The second caller waits for the first. The OS releases the lock if the
holding process dies. Works on Linux, macOS and Windows with no extra packages.
"""
from __future__ import annotations

import contextlib
import logging
import os
import sys
import time
from pathlib import Path

log = logging.getLogger(__name__)

_POLL_SECONDS = 2.0


def _try_lock(fd: int) -> bool:
    if sys.platform == "win32":
        import msvcrt

        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def _unlock(fd: int) -> None:
    try:
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


@contextlib.contextmanager
def pipeline_lock(lock_file: Path, timeout_s: float | None = None):
    """Hold the exclusive pipeline lock. Waits for the current holder; raises
    TimeoutError after `timeout_s` seconds if given."""
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_file, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        t0 = time.monotonic()
        waited = False
        while not _try_lock(fd):
            if not waited:
                log.info("another meeting is being processed; waiting for it to finish")
                waited = True
            if timeout_s is not None and time.monotonic() - t0 > timeout_s:
                raise TimeoutError(f"pipeline lock {lock_file} still held after {timeout_s:.0f}s")
            time.sleep(_POLL_SECONDS)
        if waited:
            log.info("pipeline lock acquired after %.0fs", time.monotonic() - t0)
        try:
            yield
        finally:
            _unlock(fd)
    finally:
        os.close(fd)
