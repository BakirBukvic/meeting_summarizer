"""The icon next to the clock that opens the meeting details window.

It is shown only while a recording runs. Linux uses the desktop's AppIndicator
support through tray_gtk.py; macOS (menu bar) and Windows (system tray) use the
`pystray` package. Turned on with `[details] icon = true`.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .config import CONFIG, Config

log = logging.getLogger(__name__)

_GTK_SCRIPT = Path(__file__).with_name("tray_gtk.py")
_POLL_SECONDS = 0.5


def window_command() -> list[str]:
    """Command that opens the meeting details window."""
    return [sys.executable, "-m", "meeting_summarizer.cli", "details"]


def _linux_python() -> str | None:
    """A Python that can show an AppIndicator: the one running this program, or the system one."""
    seen: list[str] = []
    for candidate in (sys.executable, "/usr/bin/python3", shutil.which("python3")):
        if not candidate or candidate in seen:
            continue
        seen.append(candidate)
        try:
            ok = subprocess.run(
                [candidate, str(_GTK_SCRIPT), "--check"],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20,
            ).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ok = False
        if ok:
            return candidate
    return None


def problem() -> str | None:
    """Why the icon cannot be shown on this machine, or None when it can."""
    if importlib.util.find_spec("tkinter") is None:
        return "the meeting details window needs tkinter (Linux: `sudo apt install python3-tk`)"
    if sys.platform.startswith("linux"):
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            return "the top bar icon needs a desktop session (no DISPLAY)"
        if _linux_python() is None:
            return (
                "the top bar icon needs GTK 3 and AppIndicator for Python "
                "(Ubuntu/Debian: `sudo apt install python3-gi gir1.2-ayatanaappindicator3-0.1`; "
                "GNOME also needs the AppIndicator extension)"
            )
        return None
    if importlib.util.find_spec("pystray") is None:
        return "the icon needs the package pystray; reinstall meeting-summarizer (`uv sync`)"
    return None


def start(cfg: Config) -> subprocess.Popen:
    """Start the icon as a child process of the daemon. Raises RuntimeError when
    it cannot run here."""
    reason = problem()
    if reason:
        raise RuntimeError(reason)
    if sys.platform.startswith("linux"):
        python = _linux_python()
        assert python is not None  # problem() checked it
        cmd = [python, str(_GTK_SCRIPT), str(cfg.session_file), str(os.getpid()), json.dumps(window_command())]
    else:
        cmd = [sys.executable, "-m", "meeting_summarizer.cli", "tray", str(os.getpid())]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        proc.wait(timeout=1.5)
    except subprocess.TimeoutExpired:
        return proc  # still running = the icon is up
    err = (proc.stderr.read() or b"").decode("utf-8", "replace").strip() if proc.stderr else ""
    raise RuntimeError(f"the icon process exited at once (code {proc.returncode}): {err}")


def _alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def run(parent_pid: int, cfg: Config = CONFIG) -> int:
    """macOS and Windows: show the icon while a recording runs; end with the daemon."""
    import pystray
    from PIL import Image, ImageDraw

    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(image).ellipse((10, 10, 54, 54), fill=(226, 56, 56, 255))
    session_file = Path(cfg.session_file)

    def _open(_icon: object = None, _item: object = None) -> None:
        subprocess.Popen(window_command())

    icon = pystray.Icon(
        "meeting-summarizer", image, "Meeting details",
        menu=pystray.Menu(pystray.MenuItem("Client, people, note…", _open, default=True)),
    )

    def _watch(icon: "pystray.Icon") -> None:
        while _alive(parent_pid):
            active = session_file.exists()
            if icon.visible != active:
                icon.visible = active
            time.sleep(_POLL_SECONDS)
        icon.stop()

    icon.run(setup=_watch)
    return 0
