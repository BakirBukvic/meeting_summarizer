from __future__ import annotations

import datetime as dt
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import uuid
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .audio import RecordingHandles, codec_extension, concat_segments, start_recording
from . import control
from .config import CONFIG, Config
from . import details as meeting_details
from . import reminder, tray
from .notify import notify
from .pipeline import SessionState, finalize
from .screenshots import ScreenshotWatcher

log = logging.getLogger("meeting_summarizer")


def _setup_logging(cfg: Config) -> None:
    cfg.log_file.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(cfg.log_file, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers = [handler]


def _write_pid(pid_file: Path) -> None:
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(str(os.getpid()), encoding="utf-8")


def _read_pid(pid_file: Path) -> int | None:
    try:
        return int(pid_file.read_text(encoding="utf-8").strip())
    except (FileNotFoundError, ValueError):
        return None


def daemon_pid(cfg: Config) -> int | None:
    """pid of the running daemon, or None. Asks the daemon over its control
    channel; on Linux a pid file whose process is a meeting-summarizer daemon
    also counts (a daemon from before the control channel existed)."""
    reply = control.send(cfg.state_dir, "ping", timeout=1.5)
    if reply and reply.get("ok"):
        return int(reply.get("pid") or 0) or None
    pid = _read_pid(cfg.pid_file)
    if pid and sys.platform.startswith("linux") and _alive(pid):
        return pid
    return None


def _alive(pid: int) -> bool:
    """True iff `pid` is currently a running meeting-summarizer daemon process.
    `os.kill(pid, 0)` alone returns true for ANY process with that pid — kernel
    pids get recycled, so a stale pidfile can falsely pin systemd in a restart
    loop. We also verify the cmdline matches our own daemon."""
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
    except (FileNotFoundError, PermissionError, OSError):
        # /proc entry gone or unreadable — treat as not-our-daemon.
        return False
    return "meeting-summarizer" in cmdline or "meeting_summarizer" in cmdline


def _alert_finalize_failed(audio_out: Path) -> None:
    """Critical desktop alert when a meeting was NOT saved. Ignores MS_TOAST_QUIET:
    a lost meeting must never be silent (5 recordings once sat unprocessed for 2 weeks).
    """
    log.error("meeting NOT saved; raw audio kept at %s", audio_out)
    notify(
        "meeting_summarizer: meeting NOT saved",
        f"Transcription failed. Audio kept at {audio_out}. See daemon.log.",
        critical=True,
        linux_args=["--urgency=critical", "--icon", "dialog-error"],
    )


def _toast(action: str, cfg: Config) -> None:
    """Fire a short desktop toast on start / stop / pause. Skipped with
    MS_TOAST_QUIET=1 (a toast is visible during screen-share).
    """
    if cfg.toast_quiet:
        return
    icons = {
        "start":   ("audio-input-microphone", "🔴"),
        "stop":    ("media-playback-stop",    "■"),
        "paused":  ("media-playback-pause",   "⏸"),
        "resumed": ("audio-input-microphone", "🔴"),
    }
    icon, glyph = icons.get(action, ("audio-input-microphone", ""))
    label = {"start": "Recording", "stop": "Stopped", "paused": "Paused", "resumed": "Recording"}.get(action, action)
    if sys.platform.startswith("linux"):
        # Icon-only toast that replaces the previous one instead of stacking.
        notify(glyph, linux_args=[
            "--urgency=low", "--expire-time=1500", "--icon", icon, "--app-name", "meeting_summarizer",
            "--hint", "string:x-canonical-private-synchronous:meeting_summarizer_state",
        ])
    else:
        notify("meeting_summarizer", label)


_LED_CODE = {
    "num lock":    0x00,  # LED_NUML
    "caps lock":   0x01,  # LED_CAPSL
    "scroll lock": 0x02,  # LED_SCROLLL
    "compose":     0x03,
    "kana":        0x04,
}
_EV_SYN, _EV_LED, _SYN_REPORT = 0x00, 0x11, 0x00
_INPUT_EVENT_FMT = "llHHi"  # input_event: timeval(long,long) + u16 type + u16 code + s32 value


def _find_keyboard_event_nodes() -> list[str]:
    """Return all /dev/input/eventN paths for devices that advertise non-empty LED
    capabilities. xset is unreliable on modern USB keyboards (its XKB state isn't
    forwarded to the kernel HID output report); writing EV_LED events to the
    evdev node IS the path the kernel uses to issue HID Set_Report. Multi-keyboard
    setups need all matching nodes hit so the right one lights up.
    """
    nodes: list[str] = []
    try:
        text = Path("/proc/bus/input/devices").read_text(encoding="utf-8")
    except OSError:
        return nodes
    block: list[str] = []
    for raw in text.splitlines() + [""]:
        line = raw.rstrip()
        if line == "":
            joined = "\n".join(block)
            if "B: LED=" in joined:
                # Skip devices with LED=0 (no LED capabilities at all).
                led_line = next((b for b in block if b.startswith("B: LED=")), "")
                cap = led_line.split("=", 1)[1].strip() if "=" in led_line else "0"
                if cap and cap != "0":
                    h = next((b for b in block if b.startswith("H:")), "")
                    for tok in h.replace(",", " ").split():
                        if tok.startswith("event"):
                            nodes.append(f"/dev/input/{tok}")
                            break
            block = []
        else:
            block.append(line)
    return nodes


def _set_openrgb(cfg: Config, state: str) -> None:
    """Set motherboard / ARGB lighting via OpenRGB CLI. Best-effort: silent if
    OpenRGB binary is missing or the call fails. State "recording"/"paused" sets
    the configured zone to the matching solid color; "off" returns to the
    configured idle mode (or off).
    """
    binary = cfg.openrgb_path
    if not binary or not Path(binary).exists():
        return
    color = {
        "recording": cfg.openrgb_color_recording,
        "paused": cfg.openrgb_color_paused,
    }.get(state)
    if color is not None:
        cmd = [
            binary,
            "--device", str(cfg.openrgb_device),
            "--zone", str(cfg.openrgb_zone),
            "--mode", "Static",
            "--color", color,
        ]
    else:
        idle = (cfg.openrgb_idle_mode or "off").strip()
        if idle.lower() in ("off", "", "none"):
            cmd = [binary, "--device", str(cfg.openrgb_device), "--mode", "Off"]
        else:
            cmd = [binary, "--device", str(cfg.openrgb_device), "--mode", idle]
    try:
        subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except OSError:
        pass


def _openrgb_static(cfg: Config, color: str) -> None:
    """Set the configured zone to a solid colour. Raises OSError when OpenRGB
    cannot be started."""
    subprocess.Popen(
        [cfg.openrgb_path, "--device", str(cfg.openrgb_device), "--zone", str(cfg.openrgb_zone),
         "--mode", "Static", "--color", color],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _set_keyboard_led(led_name: str, on: bool) -> None:
    """Toggle a keyboard LED via direct EV_LED writes to /dev/input/eventN.

    This bypasses xset (which is XKB-only on modern systems and doesn't reach
    the HID output report) and lets the kernel evdev driver issue HID Set_Report
    over USB so the LED physically lights up. Requires user membership in the
    `input` group (already true on most desktops). Best-effort: silent on errors.
    """
    code = _LED_CODE.get(led_name.strip().lower())
    if code is None:
        log.warning("unknown LED name: %r", led_name)
        return
    nodes = _find_keyboard_event_nodes()
    if not nodes:
        return
    import struct as _struct
    import time as _time
    ts = int(_time.time())
    payload = (
        _struct.pack(_INPUT_EVENT_FMT, ts, 0, _EV_LED, code, 1 if on else 0)
        + _struct.pack(_INPUT_EVENT_FMT, ts, 0, _EV_SYN, _SYN_REPORT, 0)
    )
    for path in nodes:
        try:
            with open(path, "wb", buffering=0) as f:
                f.write(payload)
        except OSError as e:
            log.debug("LED write to %s failed: %s", path, e)


INDICATOR_MODES = ("screen", "led", "openrgb", "command", "none")


def indicator_channels(cfg: Config) -> set[str]:
    """Parse and validate MS_INDICATOR_MODE. A misspelled mode raises: a recording
    with no indicator at all, when one was asked for, must not happen quietly."""
    raw = (cfg.indicator_mode or "screen").lower()
    channels = {p.strip() for p in raw.replace(";", ",").split(",") if p.strip()}
    if "both" in channels:  # legacy name for screen + led
        channels.discard("both")
        channels.update({"screen", "led"})
    unknown = channels - set(INDICATOR_MODES)
    if unknown:
        raise ValueError(
            f"unknown recording indicator {', '.join(sorted(unknown))!r}; choose from {', '.join(INDICATOR_MODES)}"
        )
    if "led" in channels and not sys.platform.startswith("linux"):
        raise ValueError("recording indicator 'led' (keyboard LED) works on Linux only; use screen, openrgb, command or none")
    if "command" in channels and not cfg.indicator_command.strip():
        raise ValueError("recording indicator 'command' needs MS_INDICATOR_COMMAND ([indicator] command)")
    channels.discard("none")
    return channels


def _run_indicator_command(cfg: Config, state: str) -> None:
    """Run the user's own indicator command for a state change. `{state}` in the
    command is replaced by recording / paused / off; MS_STATE carries the same."""
    import shlex

    try:
        argv = [part.replace("{state}", state) for part in shlex.split(cfg.indicator_command)]
        subprocess.Popen(
            argv, env={**os.environ, "MS_STATE": state},
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except Exception:
        log.exception("indicator command failed for state=%s: %s", state, cfg.indicator_command)


def _start_screen_indicator() -> subprocess.Popen | None:
    """Start the on-screen dot as a child process. It shows itself while a
    recording is active and hides otherwise."""
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "meeting_summarizer.cli", "indicator"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
    except Exception:
        log.exception("could not start the on-screen recording indicator")
        return None
    try:
        proc.wait(timeout=1.5)
    except subprocess.TimeoutExpired:
        return proc  # still running = window is up
    err = (proc.stderr.read() or b"").decode("utf-8", "replace").strip() if proc.stderr else ""
    log.error("on-screen recording indicator exited at once (code %s): %s", proc.returncode, err)
    return None


class AudioCaptureError(RuntimeError):
    """Raised when starting a recording is unsafe (no disk space, etc)."""


class _Session:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.started_at: dt.datetime | None = None
        self.handles: RecordingHandles | None = None
        self.watcher: ScreenshotWatcher | None = None
        self.audio_id: str | None = None
        self.final_path: Path | None = None
        self.segments: list[Path] = []
        self.is_paused: bool = False
        # Monotonic timestamp of the most recent pause(start) — used by the watchdog
        # to auto-stop a session that's been paused too long. None if not paused.
        self.paused_at: float | None = None
        # Monotonic timestamp when the current segment's ffmpeg started. Used by
        # the watchdog to rotate (close + open new) every N seconds for crash safety.
        self.segment_started_at: float | None = None
        # Recorded time, without pauses: seconds from finished stretches plus the
        # monotonic start of the running stretch (None while paused or stopped).
        self.recorded_before: float = 0.0
        self.recording_since: float | None = None
        self.reminders_fired: int = 0
        self._lock = threading.Lock()

    def recorded_seconds(self) -> float:
        import time as _time
        with self._lock:
            running = _time.monotonic() - self.recording_since if self.recording_since is not None else 0.0
            return self.recorded_before + running

    @property
    def active(self) -> bool:
        # Active if currently recording OR paused mid-session.
        return self.handles is not None or self.is_paused

    @property
    def paused(self) -> bool:
        return self.is_paused

    def _segment_path(self, idx: int) -> Path:
        assert self.audio_id is not None
        ext = codec_extension(self.cfg.audio_codec)
        return self.cfg.work_dir / f"{self.audio_id}.part{idx:02d}.{ext}"

    def _check_disk_space(self) -> None:
        """Raise AudioCaptureError if work_dir has less than configured free space."""
        try:
            usage = shutil.disk_usage(self.cfg.work_dir)
        except OSError as e:
            log.warning("disk_usage check failed: %s; proceeding anyway", e)
            return
        free_gb = usage.free / (1024 ** 3)
        if free_gb < self.cfg.min_free_disk_gb:
            raise AudioCaptureError(
                f"only {free_gb:.2f} GB free in {self.cfg.work_dir} "
                f"(need {self.cfg.min_free_disk_gb:.2f} GB). "
                f"Free up disk space or lower MS_MIN_FREE_DISK_GB."
            )

    def start(self) -> None:
        import time as _time
        with self._lock:
            if self.active:
                log.info("start ignored: already recording")
                return
            self.cfg.ensure_dirs()
            self._check_disk_space()
            self.started_at = dt.datetime.now()
            self.audio_id = self.started_at.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
            ext = codec_extension(self.cfg.audio_codec)
            self.final_path = self.cfg.work_dir / f"{self.audio_id}.{ext}"
            self.segments = []
            self.is_paused = False
            self.paused_at = None
            seg = self._segment_path(0)
            self.handles = start_recording(
                seg, self.cfg.sample_rate, self.cfg.audio_bitrate, codec=self.cfg.audio_codec, cfg=self.cfg,
            )
            self.segment_started_at = _time.monotonic()
            self.recorded_before = 0.0
            self.recording_since = self.segment_started_at
            self.reminders_fired = 0
            self.watcher = ScreenshotWatcher(self.cfg.screenshot_dirs)
            self.watcher.start()
            state = SessionState(
                started_at=self.started_at.isoformat(timespec="seconds"),
                audio_path=str(self.final_path),
                work_dir=str(self.cfg.work_dir),
            )
            self.cfg.session_file.parent.mkdir(parents=True, exist_ok=True)
            self.cfg.session_file.write_text(state.to_json(), encoding="utf-8")
            log.info("recording started: %s (segment 0 → %s)", self.final_path, seg)

    def toggle_pause(self) -> str | None:
        import time as _time
        with self._lock:
            if not self.active:
                return None
            if self.is_paused:
                seg = self._segment_path(len(self.segments))
                self.handles = start_recording(
                    seg, self.cfg.sample_rate, self.cfg.audio_bitrate, codec=self.cfg.audio_codec, cfg=self.cfg,
                )
                self.is_paused = False
                self.paused_at = None
                self.segment_started_at = _time.monotonic()
                self.recording_since = self.segment_started_at
                log.info("resumed: segment %d → %s", len(self.segments), seg)
                return "resumed"
            assert self.handles is not None
            handles = self.handles
            self.handles = None
            self.is_paused = True
            self.paused_at = _time.monotonic()
            if self.recording_since is not None:
                self.recorded_before += self.paused_at - self.recording_since
            self.recording_since = None
            self.segment_started_at = None
        # release lock before blocking on ffmpeg shutdown
        rc = handles.stop()
        with self._lock:
            self.segments.append(handles.output_path)
            log.info("paused: segment %d closed rc=%s (%s)", len(self.segments) - 1, rc, handles.output_path)
        return "paused"

    def rotate_segment(self) -> bool:
        """Close current ffmpeg, open a new segment file. Crash-safety boundary —
        each closed segment is a fully-flushed audio file. Returns True if rotated.
        Skipped if not actively recording (paused or stopped).
        """
        import time as _time
        with self._lock:
            if not self.active or self.is_paused or self.handles is None:
                return False
            old = self.handles
            new_seg = self._segment_path(len(self.segments) + 1)
            try:
                self.handles = start_recording(
                    new_seg, self.cfg.sample_rate, self.cfg.audio_bitrate,
                    codec=self.cfg.audio_codec, cfg=self.cfg,
                )
            except Exception:
                # Couldn't start new ffmpeg — keep old going, log, stay alive.
                log.exception("rotate: failed to start replacement ffmpeg; keeping current segment")
                self.handles = old
                return False
            self.segment_started_at = _time.monotonic()
        # release lock before blocking on old ffmpeg shutdown
        rc = old.stop()
        with self._lock:
            if old.output_path.exists() and old.output_path.stat().st_size > 0:
                self.segments.append(old.output_path)
                log.info(
                    "rotated: segment %d closed rc=%s (%s); new segment → %s",
                    len(self.segments) - 1, rc, old.output_path, new_seg,
                )
            else:
                log.warning("rotated segment was empty, discarded: %s", old.output_path)
        return True

    def stop_and_finalize(self) -> Path | None:
        with self._lock:
            if not self.active:
                log.info("stop ignored: not recording")
                return None
            assert self.watcher is not None
            assert self.started_at is not None
            assert self.final_path is not None
            handles = self.handles
            watcher = self.watcher
            started_at = self.started_at
            final_path = self.final_path
            segments = list(self.segments)
            self.handles = None
            self.watcher = None
            self.started_at = None
            self.audio_id = None
            self.final_path = None
            self.segments = []
            self.is_paused = False
            self.paused_at = None
            self.segment_started_at = None
            self.recorded_before = 0.0
            self.recording_since = None

        # Close current segment if we were recording (not paused).
        if handles is not None:
            rc = handles.stop()
            log.info("ffmpeg exited rc=%s", rc)
            if handles.output_path.exists() and handles.output_path.stat().st_size > 0:
                segments.append(handles.output_path)
            else:
                log.warning("trailing segment empty, discarded: %s", handles.output_path)

        screenshots = watcher.stop()

        # Audio capture is done; remove the session marker NOW so the indicator
        # hides immediately on stop. The full pipeline (whisper + LLM + redact)
        # can still take minutes — but the user has already stopped recording.
        try:
            self.cfg.session_file.unlink(missing_ok=True)
        except OSError:
            pass

        # Skip finalize for accidentally-short recordings (hotkey spam, mis-press).
        # Total elapsed includes any pause windows; that's fine — the goal is to
        # discard runs that produced no useful audio.
        elapsed = (dt.datetime.now() - started_at).total_seconds()
        if elapsed < self.cfg.min_recording_seconds:
            log.info(
                "recording too short (%.1fs < %.1fs min); skipping finalize, deleting %d segment(s)",
                elapsed, self.cfg.min_recording_seconds, len(segments),
            )
            for p in [*segments, meeting_details.sidecar(final_path)]:
                try:
                    Path(p).unlink(missing_ok=True)
                except OSError:
                    pass
            return None

        if not segments:
            log.error("no audio segments captured; nothing to finalize")
            try:
                self.cfg.session_file.unlink(missing_ok=True)
            except OSError:
                pass
            return None

        try:
            audio_out = concat_segments(segments, final_path)
            log.info("concatenated %d segment(s) → %s", len(segments), audio_out)
        except Exception:
            log.exception("concat failed; segments left in %s", self.cfg.work_dir)
            return None

        # Subprocess finalize: spawn a fresh Python process so torch/whisper/ollama
        # caches don't accumulate inside the long-running daemon (RAM bloat → freeze
        # after 3+ back-to-back recordings, swap thrash, fragmented CUDA arena that
        # OOMs on the next whisper load). Screenshots and the real started_at are
        # forwarded as CLI args so this path is exercised on every meeting, not just
        # screenshot-free ones. Set MS_FINALIZE_SUBPROCESS=0 to force in-process.
        if self.cfg.finalize_subprocess:
            target = self._finalize_subprocess(audio_out, screenshots, started_at)
        else:
            try:
                target = finalize(
                    audio_out, screenshots, self.cfg, started_at,
                    meeting_details.load(meeting_details.sidecar(audio_out)),
                )
            except Exception:
                log.exception("finalize failed; raw audio kept at %s", audio_out)
                target = None
        if target is None:
            _alert_finalize_failed(audio_out)
        else:
            # The details now live in the meeting folder (details.md, meta.json).
            try:
                meeting_details.sidecar(audio_out).unlink(missing_ok=True)
            except OSError:
                log.warning("could not remove %s", meeting_details.sidecar(audio_out), exc_info=True)

        try:
            self.cfg.session_file.unlink(missing_ok=True)
        except OSError:
            pass
        return target

    def _finalize_subprocess(
        self,
        audio_out: Path,
        screenshots: list[Path],
        started_at: dt.datetime,
    ) -> Path | None:
        """Run finalize in a separate Python process; return saved meeting path or None."""
        cmd = [
            sys.executable, "-m", "meeting_summarizer.cli", "process", str(audio_out),
            "--started-at", started_at.isoformat(timespec="seconds"),
        ]
        for s in screenshots:
            cmd.extend(["--screenshot", str(s)])
        details_file = meeting_details.sidecar(audio_out)
        if details_file.exists():
            cmd.extend(["--details", str(details_file)])
        log.info("finalize subprocess: %s", " ".join(cmd))
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                # UTF-8 both ways: transcripts and names are not ASCII, and Windows
                # would otherwise use its legacy code page for the pipe.
                encoding="utf-8",
                errors="replace",
                env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
                timeout=3600,  # 1h per meeting; long enough for ~2h audio on slow GPU
            )
        except subprocess.TimeoutExpired:
            log.exception("finalize subprocess timed out; raw audio kept at %s", audio_out)
            return None
        except OSError:
            log.exception("could not spawn finalize subprocess; raw audio kept at %s", audio_out)
            return None
        # Always forward the subprocess's stderr (which carries Python logging) into
        # daemon.log so pipeline-internal warnings (pyannote licence missing,
        # sentence-transformers fallback to hash, etc.) survive a successful run.
        # Without this the subprocess's logs vanish on rc=0 and silent regressions
        # are invisible until the user inspects the meeting folder by hand.
        for line in proc.stderr.splitlines():
            if line.strip():
                log.info("finalize: %s", line)
        if proc.returncode != 0:
            log.error("finalize subprocess rc=%s. stderr tail:\n%s",
                      proc.returncode, "\n".join(proc.stderr.splitlines()[-20:]))
            return None
        # CLI prints "saved: <path>" on success.
        for line in proc.stdout.splitlines():
            if line.startswith("saved: "):
                return Path(line.removeprefix("saved: ").strip())
        log.warning("finalize subprocess returned 0 but no 'saved:' marker; check the meeting dir")
        return None


def _recover_orphans(cfg: Config) -> None:
    """On daemon startup, look for orphan recording artifacts from a previous crash.

    Two cases:
      1. session.json exists → daemon was killed mid-recording. The work_dir
         contains the segment files. Concat them and queue a finalize.
      2. work_dir contains *.flac/*.mp3 with no matching session.json → already-
         interrupted recordings; rename to .orphan-<ts> for the user to inspect.
    """
    work_dir = cfg.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    if cfg.session_file.exists():
        try:
            state = json.loads(cfg.session_file.read_text(encoding="utf-8"))
            audio_path = Path(state.get("audio_path", ""))
            ts_iso = state.get("started_at", "")
            log.warning("orphan session detected: %s (started %s) — will queue finalize",
                        audio_path, ts_iso)
            # Find segments matching the audio_id stem
            stem = audio_path.stem  # e.g. 20260502-130807-fab723
            segments = sorted(work_dir.glob(f"{stem}.part*"))
            if segments:
                try:
                    out = concat_segments(segments, audio_path)
                    said = meeting_details.sidecar(Path(out))
                    log.info("orphan concat → %s; finalize on demand via "
                             "`meeting-summarizer process %s%s`", out, out,
                             f" --details {said}" if said.exists() else "")
                except Exception:
                    log.exception("orphan concat failed; segments left in work_dir")
            else:
                log.warning("no segment files for orphan; nothing to recover")
        except Exception:
            log.exception("orphan recovery failed")
        finally:
            try:
                cfg.session_file.unlink(missing_ok=True)
            except OSError:
                pass

    # Sweep stale segment files older than 7 days, rename so they don't clutter the
    # active workdir indefinitely. User can still find them.
    import time as _t
    cutoff = _t.time() - 7 * 24 * 3600
    for f in work_dir.glob("*.part*"):
        try:
            if f.stat().st_mtime < cutoff:
                f.rename(f.with_suffix(f.suffix + ".orphan"))
                log.info("renamed stale segment to .orphan: %s", f.name)
        except OSError:
            pass


def run_daemon(cfg: Config = CONFIG) -> int:
    cfg.ensure_dirs()
    _setup_logging(cfg)
    try:
        channels = indicator_channels(cfg)
        reminders = reminder.reminder_types(cfg)
        if cfg.details_icon and (reason := tray.problem()):
            raise ValueError(f"[details] icon = true cannot work here: {reason}")
    except ValueError as exc:
        log.error("%s", exc)
        print(str(exc), file=sys.stderr)
        return 2

    existing = daemon_pid(cfg)
    if existing:
        print(f"daemon already running pid={existing}", file=sys.stderr)
        return 1
    _write_pid(cfg.pid_file)

    # Recover from a previous crash before doing anything else.
    _recover_orphans(cfg)

    session = _Session(cfg)
    stop_event = threading.Event()

    # Debounce: collapse rapid key repeats into a single press.
    _last_press = {"toggle": 0.0, "pause": 0.0}
    _debounce_lock = threading.Lock()

    def _debounced(kind: str) -> bool:
        """Return True if this press should be IGNORED (within debounce window)."""
        ms = cfg.hotkey_debounce_ms
        if ms <= 0:
            return False
        import time as _t
        now = _t.monotonic() * 1000.0
        with _debounce_lock:
            last = _last_press.get(kind, 0.0)
            if now - last < ms:
                log.info("hotkey: %s debounced (%.0fms < %dms)", kind, now - last, ms)
                return True
            _last_press[kind] = now
        return False

    def _set_indicators(state: str) -> None:
        # state ∈ {"recording", "paused", "off"}.
        if "led" in channels:
            # Keyboard LED stays on for recording + paused (still in a session).
            _set_keyboard_led(cfg.indicator_led, state != "off")
        if "openrgb" in channels:
            _set_openrgb(cfg, state)
        if "command" in channels:
            _run_indicator_command(cfg, state)
        # The on-screen dot is a child process that polls cfg.session_file —
        # nothing to flip here.

    def _session_state() -> str:
        if not session.active:
            return "off"
        return "paused" if session.is_paused else "recording"

    def _restore_light() -> None:
        # After a reminder flash: back to the indicator's colour for the current
        # state, or to the idle lighting when OpenRGB is not a recording indicator.
        _set_openrgb(cfg, _session_state() if "openrgb" in channels else "off")

    def _restore_led() -> None:
        _set_keyboard_led(cfg.indicator_led, "led" in channels and session.active)

    reminder_hw = reminder.Hardware(
        light_color=lambda color: _openrgb_static(cfg, color),
        light_restore=_restore_light,
        led_set=lambda on: _set_keyboard_led(cfg.indicator_led, on),
        led_restore=_restore_led,
    )

    def _remind_now() -> None:
        """`meeting-summarizer remind`: send the reminder once, to try the settings."""
        try:
            types, problems = reminder.check(cfg)
            if problems:
                raise ValueError("; ".join(problems))
            failed = reminder.fire(cfg, types, int(session.recorded_seconds() // 60), reminder_hw)
        except Exception as exc:
            log.exception("reminder test failed")
            failed, problems = ["reminder"], [str(exc)]
        if failed:
            notify(
                "meeting_summarizer: reminder failed", "; ".join(problems) or f"failed: {', '.join(failed)}. See daemon.log.",
                critical=True, linux_args=["--urgency=critical", "--expire-time=8000", "--icon", "dialog-error"],
            )

    def _toggle() -> None:
        if _debounced("toggle"):
            return
        if session.active:
            log.info("hotkey: stop")
            _toast("stop", cfg)
            _set_indicators("off")
            threading.Thread(target=session.stop_and_finalize, daemon=True).start()
        else:
            log.info("hotkey: start")
            try:
                session.start()
                _toast("start", cfg)
                _set_indicators("recording")
            except AudioCaptureError as e:
                log.error("start refused: %s", e)
                # Error toast (overrides MS_TOAST_QUIET so the user actually sees it).
                notify(
                    "meeting_summarizer: cannot start", str(e), critical=True,
                    linux_args=["--urgency=critical", "--expire-time=5000", "--icon", "dialog-error"],
                )
            except Exception:
                log.exception("start failed")

    def _toggle_pause() -> None:
        if _debounced("pause"):
            return
        result = session.toggle_pause()
        if result is None:
            log.info("hotkey: pause ignored (not recording)")
        else:
            log.info("hotkey: %s", result)
            _toast(result, cfg)
            # Keyboard LED stays on (still in a session); OpenRGB switches color.
            _set_indicators("paused" if result == "paused" else "recording")

    def _on_signal(signum, _frame):
        log.info("signal %s, shutting down", signum)
        _set_indicators("off")
        if session.active:
            try:
                session.stop_and_finalize()
            except Exception:
                log.exception("shutdown finalize failed")
        stop_event.set()

    # Clear any stale LED state from a previous crash.
    if "led" in channels:
        _set_keyboard_led(cfg.indicator_led, False)

    # Watchdog thread: detect (a) ffmpeg dying mid-recording and (b) a session that's
    # been paused for longer than cfg.pause_timeout_seconds (forgot to resume).
    # Runs every cfg.ffmpeg_watchdog_seconds. Daemon-mode thread, dies with the daemon.
    def _watchdog() -> None:
        import time as _t
        while not stop_event.is_set():
            try:
                # 1. ffmpeg liveness: detect crashed encoder
                if session.active and session.handles is not None:
                    proc = session.handles.process
                    rc = proc.poll()
                    if rc is not None:
                        log.error(
                            "ffmpeg died unexpectedly (rc=%s) while session active; "
                            "stopping and finalizing what we captured",
                            rc,
                        )
                        _set_indicators("off")
                        _toast("stop", cfg)
                        threading.Thread(target=session.stop_and_finalize, daemon=True).start()

                # 2. Pause-too-long auto-stop
                if session.is_paused and session.paused_at is not None:
                    paused_for = _t.monotonic() - session.paused_at
                    if cfg.pause_timeout_seconds > 0 and paused_for > cfg.pause_timeout_seconds:
                        log.warning(
                            "pause exceeded %ds (currently %.0fs); auto-stopping session",
                            int(cfg.pause_timeout_seconds), paused_for,
                        )
                        _set_indicators("off")
                        _toast("stop", cfg)
                        threading.Thread(target=session.stop_and_finalize, daemon=True).start()

                # 3. Segment rotation: every N seconds close the current segment and
                #    start a new one. Crash-safety: each closed segment is a fully-
                #    flushed audio file; on crash we lose at most this many seconds.
                if (cfg.segment_rotation_seconds > 0
                        and session.active
                        and not session.is_paused
                        and session.handles is not None
                        and session.segment_started_at is not None):
                    seg_age = _t.monotonic() - session.segment_started_at
                    if seg_age > cfg.segment_rotation_seconds:
                        log.info("rotating segment after %.0fs", seg_age)
                        threading.Thread(target=session.rotate_segment, daemon=True).start()

                # 4. Reminder that the recording is still running.
                if reminders and session.active and not session.is_paused:
                    recorded = session.recorded_seconds()
                    if reminder.due(recorded, session.reminders_fired,
                                    cfg.reminder_after_minutes, cfg.reminder_repeat_minutes):
                        session.reminders_fired += 1
                        reminder.fire(cfg, reminders, int(recorded // 60), reminder_hw)
            except Exception:
                log.exception("watchdog iteration failed")
            stop_event.wait(max(1.0, cfg.ffmpeg_watchdog_seconds))

    threading.Thread(target=_watchdog, name="ms-watchdog", daemon=True).start()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    # Unix-only signals; `meeting-summarizer toggle|pause|stop-daemon` use the
    # control channel below on every system.
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _on_signal)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, lambda *_: _toggle())
        signal.signal(signal.SIGUSR2, lambda *_: _toggle_pause())

    control_server = control.ControlServer(cfg.state_dir, {
        "toggle": _toggle,
        "pause": _toggle_pause,
        "stop": lambda: _on_signal("control-stop", None),
        "remind": _remind_now,
    })
    control_server.start()

    try:
        from pynput import keyboard
    except ImportError:
        log.error("pynput not installed; install with `uv sync` first")
        return 2

    screen_indicator = _start_screen_indicator() if "screen" in channels else None
    details_icon: subprocess.Popen | None = None
    if cfg.details_icon:
        try:
            details_icon = tray.start(cfg)
            log.info("meeting details icon started (pid %s)", details_icon.pid)
        except RuntimeError as exc:
            log.error("meeting details icon: %s", exc)
            print(f"meeting details icon: {exc}", file=sys.stderr)
            control_server.close()
            cfg.pid_file.unlink(missing_ok=True)
            return 2
    log.info("daemon up; hotkey=%s pause_hotkey=%s", cfg.hotkey, cfg.pause_hotkey)
    if reminders:
        log.info(
            "reminder after %g recorded min, repeat every %g min, types=%s",
            cfg.reminder_after_minutes, cfg.reminder_repeat_minutes, ",".join(sorted(reminders)),
        )
    bindings = {cfg.hotkey: _toggle}
    if cfg.pause_hotkey and cfg.pause_hotkey != cfg.hotkey:
        bindings[cfg.pause_hotkey] = _toggle_pause
    try:
        with keyboard.GlobalHotKeys(bindings):
            stop_event.wait()
    finally:
        control_server.close()
        if screen_indicator is not None and screen_indicator.poll() is None:
            screen_indicator.terminate()
        if details_icon is not None and details_icon.poll() is None:
            details_icon.terminate()
        try:
            cfg.pid_file.unlink(missing_ok=True)
        except OSError:
            pass
    return 0
