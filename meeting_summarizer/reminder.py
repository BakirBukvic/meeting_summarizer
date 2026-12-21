"""Reminder that a recording is still running, after a set number of recorded minutes.

Settings live in `[reminder]`. Types, any combination:
  screen   desktop notification; its words are [reminder] title and message
  sound    a short sound through the speakers (it is also captured as computer sound)
  openrgb  motherboard / case lighting flashes a colour, then returns to what it showed
  led      a keyboard LED blinks (Linux)
  command  your own command, with {minutes} replaced by the recorded minutes
"""
from __future__ import annotations

import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import Config
from .notify import notify

log = logging.getLogger(__name__)

REMINDER_TYPES = ("screen", "sound", "openrgb", "led", "command")

_QUIET = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
_LINUX_PLAYERS = ("paplay", "pw-play", "canberra-gtk-play")
_BLINKS = 4
_BLINK_SECONDS = 0.3


@dataclass(frozen=True)
class Hardware:
    """What the daemon lends the reminder: the light and the keyboard LED, and how
    to put each back to what the recording indicator wants at that moment."""
    light_color: Callable[[str], None]
    light_restore: Callable[[], None]
    led_set: Callable[[bool], None]
    led_restore: Callable[[], None]


def enabled(cfg: Config) -> bool:
    return cfg.reminder_after_minutes > 0


def _default_sound() -> Path:
    if sys.platform == "darwin":
        return Path("/System/Library/Sounds/Glass.aiff")
    if sys.platform == "win32":
        return Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Media" / "notify.wav"
    return Path("/usr/share/sounds/freedesktop/stereo/complete.oga")


def sound_file(cfg: Config) -> Path:
    return Path(cfg.reminder_sound).expanduser() if cfg.reminder_sound.strip() else _default_sound()


def sound_command(cfg: Config) -> list[str]:
    """Command that plays the reminder sound. Raises ValueError when it cannot be played."""
    path = sound_file(cfg)
    if not path.is_file():
        raise ValueError(f"reminder sound {path} does not exist; set [reminder] sound to a sound file")
    if sys.platform == "darwin":
        return ["afplay", str(path)]
    if sys.platform == "win32":
        if path.suffix.lower() != ".wav":
            raise ValueError(f"reminder sound {path}: Windows plays .wav files only")
        quoted = "'" + str(path).replace("'", "''") + "'"
        return ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command",
                f"(New-Object System.Media.SoundPlayer {quoted}).PlaySync()"]
    for player in _LINUX_PLAYERS:
        found = shutil.which(player)
        if found:
            return [found, *(["-f"] if player == "canberra-gtk-play" else []), str(path)]
    raise ValueError(f"reminder type 'sound' needs one of {', '.join(_LINUX_PLAYERS)} on PATH")


# Windows shows the notification as a balloon tip, which holds 63 and 255 characters.
_WINDOWS_TITLE_MAX, _WINDOWS_MESSAGE_MAX = 63, 255


def text(cfg: Config, minutes: int) -> tuple[str, str]:
    """Title and message of the on-screen reminder. Raises ValueError on a
    placeholder other than {minutes}, an empty title, or text Windows cannot show."""
    out = []
    for key, template in (("title", cfg.reminder_title), ("message", cfg.reminder_message)):
        try:
            out.append(template.format(minutes=minutes).strip())
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError(
                f"[reminder] {key} {template!r}: only {{minutes}} can be used as a placeholder "
                f"(write {{{{ and }}}} for plain braces): {exc!r}"
            ) from exc
    title, message = out
    if not title:
        raise ValueError("[reminder] title is empty")
    if sys.platform == "win32" and (len(title) > _WINDOWS_TITLE_MAX or len(message) > _WINDOWS_MESSAGE_MAX):
        raise ValueError(
            f"[reminder] title and message can be at most {_WINDOWS_TITLE_MAX} and {_WINDOWS_MESSAGE_MAX} "
            f"characters on Windows (they are {len(title)} and {len(message)})"
        )
    return title, message


def check(cfg: Config) -> tuple[set[str], list[str]]:
    """The configured reminder types and every reason they cannot work here."""
    raw = (cfg.reminder_types or "").lower()
    types = {p.strip() for p in raw.replace(";", ",").split(",") if p.strip()}
    problems: list[str] = []
    if cfg.reminder_after_minutes < 0 or cfg.reminder_repeat_minutes < 0:
        problems.append("[reminder] after_minutes and repeat_minutes cannot be negative")
    unknown = types - set(REMINDER_TYPES)
    if unknown:
        problems.append(f"unknown reminder type {', '.join(sorted(unknown))!r}; choose from {', '.join(REMINDER_TYPES)}")
    if not types:
        problems.append(f"[reminder] types is empty; choose from {', '.join(REMINDER_TYPES)}")
    if "screen" in types:
        if sys.platform.startswith("linux") and not shutil.which("notify-send"):
            problems.append("reminder type 'screen' needs notify-send (package libnotify-bin)")
        try:
            # 6000 minutes = the longest text a recording of 100 hours would produce.
            text(cfg, 6000)
        except ValueError as exc:
            problems.append(str(exc))
    if "sound" in types:
        try:
            sound_command(cfg)
        except ValueError as exc:
            problems.append(str(exc))
    if "openrgb" in types:
        if not cfg.openrgb_path or not Path(cfg.openrgb_path).exists():
            problems.append(f"reminder type 'openrgb': OpenRGB not found at {cfg.openrgb_path!r}; set [indicator] openrgb_path")
        if not re.fullmatch(r"[0-9a-fA-F]{6}", cfg.reminder_color):
            problems.append(f"[reminder] color {cfg.reminder_color!r} must be six hex digits such as 00FF00")
        if cfg.reminder_flash_seconds <= 0:
            problems.append("[reminder] flash_seconds must be above 0")
    if "led" in types:
        if not sys.platform.startswith("linux"):
            problems.append("reminder type 'led' (keyboard LED) works on Linux only")
        else:
            from .daemon import _find_keyboard_event_nodes  # daemon imports this module

            if not _find_keyboard_event_nodes():
                problems.append("reminder type 'led': no keyboard with LEDs found under /dev/input")
    if "command" in types and not cfg.reminder_command.strip():
        problems.append("reminder type 'command' needs [reminder] command")
    return types & set(REMINDER_TYPES), problems


def reminder_types(cfg: Config) -> set[str]:
    """Types to fire, or an empty set when the reminder is off. Raises ValueError on
    a setting that cannot work: a reminder that was asked for must not stay silent."""
    if not enabled(cfg):
        if cfg.reminder_after_minutes < 0:
            raise ValueError("[reminder] after_minutes cannot be negative")
        return set()
    types, problems = check(cfg)
    if problems:
        raise ValueError("; ".join(problems))
    return types


def due(recorded_seconds: float, fired: int, after_minutes: float, repeat_minutes: float) -> bool:
    """True when reminder number `fired + 1` should go out. Paused time is not
    part of `recorded_seconds`."""
    if after_minutes <= 0:
        return False
    if fired == 0:
        return recorded_seconds >= after_minutes * 60
    if repeat_minutes <= 0:
        return False
    return recorded_seconds >= (after_minutes + fired * repeat_minutes) * 60


def _blink(hw: Hardware, stop: threading.Event) -> None:
    try:
        for _ in range(_BLINKS):
            hw.led_set(False)
            if stop.wait(_BLINK_SECONDS):
                break
            hw.led_set(True)
            if stop.wait(_BLINK_SECONDS):
                break
    finally:
        hw.led_restore()


def fire(cfg: Config, types: set[str], minutes: int, hw: Hardware) -> list[str]:
    """Send one reminder through every type. Returns the types that failed; each
    failure is logged with its cause."""
    failed: list[str] = []
    log.info("reminder: %d min recorded; types=%s", minutes, ",".join(sorted(types)))
    if "screen" in types:
        title, message = text(cfg, minutes)
        shown = notify(
            title, message,
            linux_args=["--urgency=normal", "--expire-time=8000", "--icon", "media-record"],
        )
        if not shown:
            log.error("reminder: desktop notification could not be shown")
            failed.append("screen")
    if "sound" in types:
        try:
            subprocess.Popen(sound_command(cfg), **_QUIET)
        except (OSError, ValueError):
            log.exception("reminder: sound failed")
            failed.append("sound")
    if "openrgb" in types:
        try:
            hw.light_color(cfg.reminder_color)
            timer = threading.Timer(cfg.reminder_flash_seconds, hw.light_restore)
            timer.daemon = True
            timer.start()
        except Exception:
            log.exception("reminder: lighting failed")
            failed.append("openrgb")
    if "led" in types:
        threading.Thread(target=_blink, args=(hw, threading.Event()), name="ms-reminder-led", daemon=True).start()
    if "command" in types:
        try:
            argv = [part.replace("{minutes}", str(minutes)) for part in shlex.split(cfg.reminder_command)]
            subprocess.Popen(argv, env={**os.environ, "MS_MINUTES": str(minutes)}, **_QUIET)
        except Exception:
            log.exception("reminder: command failed: %s", cfg.reminder_command)
            failed.append("command")
    return failed
