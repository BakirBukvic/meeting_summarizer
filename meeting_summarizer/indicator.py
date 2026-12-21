"""Always-on-top recording indicator.

A round red dot with a subtle pulse, drawn on a Canvas so it's actually a circle
not a flat square. Hidden when idle, visible while recording — polls the daemon's
`session.json` so it survives daemon restarts.

Run as: `meeting-summarizer indicator &`. No text saying "recording".

Env knobs (override in .env):
  MS_INDICATOR_CORNER   top-left | top-right | bottom-left | bottom-right  (default bottom-right)
  MS_INDICATOR_OFFSET_X / _Y   pixels from corner  (default 18)
  MS_INDICATOR_SIZE     diameter in px  (default 22)
  MS_INDICATOR_COLOR    hex/name        (default #e23838)
  MS_INDICATOR_PULSE    1 to enable pulse, 0 to disable  (default 1)
"""
from __future__ import annotations

import logging
import math
import os
import sys
import time
from pathlib import Path

from .config import CONFIG, Config

log = logging.getLogger(__name__)

POLL_MS = 400
PULSE_PERIOD_S = 1.6
PULSE_TICK_MS = 60


def _try_import_tk():
    try:
        import tkinter as tk
        return tk
    except ImportError:
        return None


def _position(sw: int, sh: int, size: int, corner: str, ox: int, oy: int) -> str:
    s = size
    corner = corner.lower()
    if corner == "top-left":
        x, y = ox, oy
    elif corner == "bottom-left":
        x, y = ox, sh - s - oy
    elif corner == "top-right":
        x, y = sw - s - ox, oy
    else:  # bottom-right (default)
        x, y = sw - s - ox, sh - s - oy
    return f"{s}x{s}+{x}+{y}"


def run(cfg: Config = CONFIG) -> int:
    tk = _try_import_tk()
    if tk is None:
        print(
            "tkinter not available. Install with `sudo apt install python3-tk` "
            "and re-run.", file=sys.stderr,
        )
        return 2

    corner = os.environ.get("MS_INDICATOR_CORNER", "bottom-right")
    size = max(8, int(os.environ.get("MS_INDICATOR_SIZE", "22")))
    ox = int(os.environ.get("MS_INDICATOR_OFFSET_X", "18"))
    oy = int(os.environ.get("MS_INDICATOR_OFFSET_Y", "18"))
    color_recording = os.environ.get("MS_INDICATOR_COLOR", "#e23838")
    pulse_on = os.environ.get("MS_INDICATOR_PULSE", "1") != "0"
    # Canvas background that we ask the WM to treat as transparent. On X11 with
    # a compositor we mask via the global alpha; the colored circle stays opaque
    # because it's a foreground draw. Use a near-black bg so even without a
    # compositor it blends into most desktops better than a flat color.
    bg = "#101010"

    root = tk.Tk()
    root.title("ms_indicator")
    root.overrideredirect(True)              # no titlebar / chrome
    root.attributes("-topmost", True)
    root.configure(bg=bg)
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry(_position(sw, sh, size, corner, ox, oy))
    root.withdraw()

    canvas = tk.Canvas(root, width=size, height=size, bg=bg, highlightthickness=0, bd=0)
    canvas.pack(fill="both", expand=True)
    pad = 1  # tiny inset so the circle isn't clipped on edges
    dot = canvas.create_oval(pad, pad, size - pad, size - pad,
                             fill=color_recording, outline="")

    visible = {"on": False}
    session_file = Path(cfg.session_file)
    start_time = {"t": 0.0}

    def _set_alpha(a: float) -> None:
        try:
            root.attributes("-alpha", max(0.0, min(1.0, a)))
        except tk.TclError:
            pass

    def _tick() -> None:
        active = session_file.exists()
        if active and not visible["on"]:
            root.geometry(_position(sw, sh, size, corner, ox, oy))
            root.deiconify()
            root.lift()
            visible["on"] = True
            start_time["t"] = time.monotonic()
        elif not active and visible["on"]:
            root.withdraw()
            visible["on"] = False
        if visible["on"] and pulse_on:
            phase = (time.monotonic() - start_time["t"]) / PULSE_PERIOD_S
            # 0.55 → 1.0 → 0.55 cosine pulse (slower attack, breath-like).
            a = 0.775 + 0.225 * math.cos(2 * math.pi * phase)
            _set_alpha(a)
        elif visible["on"]:
            _set_alpha(0.95)
        # Tick faster while visible (smooth pulse) and slower while idle (cheap poll).
        delay = PULSE_TICK_MS if visible["on"] and pulse_on else POLL_MS
        root.after(delay, _tick)

    root.after(POLL_MS, _tick)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    return 0
