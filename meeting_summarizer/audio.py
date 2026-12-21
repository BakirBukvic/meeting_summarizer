from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


class AudioError(RuntimeError):
    pass


def _pactl(*args: str) -> str:
    try:
        return subprocess.check_output(["pactl", *args], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        raise AudioError(f"pactl {' '.join(args)} failed: {e}") from e


def detect_default_mic_source() -> str:
    return _pactl("get-default-source")


def detect_default_sink_monitor() -> str:
    sink = _pactl("get-default-sink")
    return f"{sink}.monitor"


@dataclass
class RecordingHandles:
    process: subprocess.Popen[bytes]
    output_path: Path
    mic_source: str
    monitor_source: str

    def stop(self, timeout: float = 5.0) -> int:
        if self.process.poll() is not None:
            return self.process.returncode
        # ffmpeg shuts down cleanly and finalizes the file on SIGINT, or on "q" on
        # its stdin where there are no Unix signals (Windows).
        if os.name == "posix":
            self.process.send_signal(signal.SIGINT)
        else:
            try:
                self.process.stdin.write(b"q")
                self.process.stdin.flush()
            except (OSError, AttributeError, ValueError):
                log.warning("could not send 'q' to ffmpeg; terminating it", exc_info=True)
                self.process.terminate()
        try:
            return self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            log.warning("ffmpeg did not exit on SIGINT, terminating")
            self.process.terminate()
            try:
                return self.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.process.kill()
                return self.process.wait()


def codec_extension(codec: str) -> str:
    return {"flac": "flac", "opus": "opus", "mp3": "mp3"}.get(codec.lower(), "mp3")


def _encoder_args(codec: str, bitrate: str) -> list[str]:
    c = codec.lower()
    if c == "flac":
        # compression_level 5 = default, ~speed/size tradeoff for streaming write.
        return ["-c:a", "flac", "-compression_level", "5"]
    if c == "opus":
        return ["-c:a", "libopus", "-b:a", bitrate, "-vbr", "on", "-application", "voip"]
    return ["-c:a", "libmp3lame", "-b:a", bitrate]


AUDIO_BACKENDS = ("pulse", "avfoundation", "dshow")


def recording_inputs(backend: str, mic: str, system: str) -> tuple[list[str], str, str]:
    """ffmpeg input arguments for the microphone and the computer's own sound.

    Returns (args, mic_label, system_label). system_label is "" when only the
    microphone is recorded, which happens only when the user set system = "none".
    Anything that cannot be resolved raises AudioError with what to configure:
    a meeting recorded without the other side must never happen by accident.
    """
    backend = (backend or "pulse").lower()
    mic_only = system.strip().lower() == "none"
    if backend == "pulse":
        mic = mic or detect_default_mic_source()
        system = "" if mic_only else (system or detect_default_sink_monitor())
        args = ["-f", "pulse", "-i", mic]
        if system:
            args += ["-f", "pulse", "-i", system]
        return args, mic, system
    if backend == "avfoundation":
        mic = mic or "default"
        if not system:
            raise AudioError(
                "macOS has no built-in way to record the computer's sound. Install a loopback "
                "audio device, then set [audio] system to its name as shown by "
                "`meeting-summarizer devices` (or set system = \"none\" to record the microphone only)."
            )
        system = "" if mic_only else system
        args = ["-f", "avfoundation", "-i", f":{mic}"]
        if system:
            args += ["-f", "avfoundation", "-i", f":{system}"]
        return args, mic, system
    if backend == "dshow":
        if not mic or not system:
            raise AudioError(
                "On Windows name the devices: set [audio] mic and [audio] system to names shown by "
                "`meeting-summarizer devices`. system is a device that carries the computer's sound "
                "(\"Stereo Mix\" or a virtual audio cable); system = \"none\" records the microphone only."
            )
        system = "" if mic_only else system
        args = ["-f", "dshow", "-i", f"audio={mic}"]
        if system:
            args += ["-f", "dshow", "-i", f"audio={system}"]
        return args, mic, system
    raise AudioError(f"unknown audio backend {backend!r}; choose from {', '.join(AUDIO_BACKENDS)}")


def list_devices_command(backend: str) -> list[str]:
    backend = (backend or "pulse").lower()
    if backend == "pulse":
        return ["pactl", "list", "short", "sources"]
    if backend == "avfoundation":
        return ["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""]
    if backend == "dshow":
        return ["ffmpeg", "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"]
    raise AudioError(f"unknown audio backend {backend!r}; choose from {', '.join(AUDIO_BACKENDS)}")


def start_recording(
    output_path: Path,
    sample_rate: int = 48000,
    bitrate: str = "128k",
    codec: str = "flac",
    cfg=None,
) -> RecordingHandles:
    if shutil.which("ffmpeg") is None:
        raise AudioError("ffmpeg not found on PATH")

    if cfg is None:
        from .config import CONFIG as cfg
    inputs, mic, monitor = recording_inputs(cfg.audio_backend, cfg.audio_mic, cfg.audio_system)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Stereo: mic→L, monitor→R. Lets diarization assign speakers by channel
    # (You = L, Others = R) instead of relying on voice-embedding clustering.
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "warning",
        "-y",
        *inputs,
        "-filter_complex",
        (
            "[0:a]pan=mono|c0=c0[m];"
            "[1:a]pan=mono|c0=0.5*c0+0.5*c1[s];"
            "[m][s]join=inputs=2:channel_layout=stereo[a]"
        ) if monitor else (
            # Microphone only: keep the stereo layout, right channel silent.
            "[0:a]pan=stereo|c0=c0|c1=0*c0[a]"
        ),
        "-map", "[a]",
        "-ac", "2",
        "-ar", str(sample_rate),
        *_encoder_args(codec, bitrate),
        str(output_path),
    ]
    log.info("starting ffmpeg: codec=%s sr=%d mic=%s monitor=%s out=%s",
             codec, sample_rate, mic, monitor, output_path)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL if os.name == "posix" else subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        **({"start_new_session": True} if os.name == "posix" else {}),
        env={**os.environ},
    )
    return RecordingHandles(process=proc, output_path=output_path, mic_source=mic, monitor_source=monitor)


def concat_segments(segments: list[Path], output: Path) -> Path:
    """Combine recorded segments into one mp3 at *output*.

    Single segment: rename. Multiple: ffmpeg concat demuxer with stream copy
    (segments share codec/sample-rate/bitrate so this is lossless and fast).
    On stream-copy failure, fall back to re-encode.
    """
    if not segments:
        raise AudioError("no segments to concat")
    segments = [Path(s) for s in segments if Path(s).exists() and Path(s).stat().st_size > 0]
    if not segments:
        raise AudioError("all segments missing or empty")

    output.parent.mkdir(parents=True, exist_ok=True)
    if len(segments) == 1:
        if segments[0] != output:
            segments[0].replace(output)
        return output

    list_file = output.with_suffix(output.suffix + ".concat.txt")
    list_file.write_text("".join(f"file '{p.as_posix()}'\n" for p in segments), encoding="utf-8")
    try:
        try:
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-y",
                 "-f", "concat", "-safe", "0",
                 "-i", str(list_file),
                 "-c", "copy",
                 str(output)],
                check=True,
            )
        except subprocess.CalledProcessError:
            log.warning("concat stream-copy failed, falling back to re-encode")
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-y",
                 "-f", "concat", "-safe", "0",
                 "-i", str(list_file),
                 "-c:a", "libmp3lame", "-b:a", "128k",
                 str(output)],
                check=True,
            )
    finally:
        list_file.unlink(missing_ok=True)

    for p in segments:
        if p != output:
            p.unlink(missing_ok=True)
    return output
