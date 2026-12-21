"""Desktop notifications on Linux, macOS and Windows, using what each system ships."""
from __future__ import annotations

import html
import logging
import shutil
import subprocess
import sys

log = logging.getLogger(__name__)

_QUIET = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}


def _command(title: str, body: str, critical: bool, linux_args: list[str] | None) -> list[str] | None:
    if sys.platform == "darwin":
        script = f"display notification {_osa(body)} with title {_osa(title)}"
        return ["osascript", "-e", script]
    if sys.platform == "win32":
        ps = (
            "[void][System.Reflection.Assembly]::LoadWithPartialName('System.Windows.Forms');"
            "$n = New-Object System.Windows.Forms.NotifyIcon;"
            "$n.Icon = [System.Drawing.SystemIcons]::Information;"
            "$n.Visible = $true;"
            f"$n.ShowBalloonTip(5000, {_ps(title)}, {_ps(body or ' ')}, 'None');"
            "Start-Sleep -Seconds 6; $n.Dispose()"
        )
        return ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps]
    if not shutil.which("notify-send"):
        return None
    args = linux_args if linux_args is not None else ["--urgency=critical" if critical else "--urgency=low"]
    # "--" keeps text that starts with a dash from being read as an option; the
    # body is Pango markup on Linux, so & < > are escaped to show as typed.
    return ["notify-send", *args, "--", title, *([html.escape(body, quote=False)] if body else [])]


def _osa(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _ps(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def notify(title: str, body: str = "", critical: bool = False, linux_args: list[str] | None = None) -> bool:
    """Show a notification. Returns False when the system has no notifier or it
    failed to start; the caller has already logged the event itself."""
    cmd = _command(title, body, critical, linux_args)
    if cmd is None:
        return False
    try:
        subprocess.Popen(cmd, **_QUIET)
        return True
    except OSError:
        log.warning("desktop notification failed to start: %s", cmd[0], exc_info=True)
        return False
