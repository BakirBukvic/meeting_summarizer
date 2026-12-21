"""Pick models that fit this machine.

The numbers behind the choices:

Speech (faster-whisper large-v3, measured on an RTX 3090, beam 8):
    float16        4.3 GB peak GPU memory
    int8_float16   2.5 GB peak GPU memory
  On CPU the `small` model with int8 needs about 1.5 GB of RAM (faster-whisper
  README benchmark). faster-whisper runs on NVIDIA GPUs or the CPU; it has no
  Apple GPU support.

LLM (Ollama download sizes from ollama.com/library/qwen3):
    qwen3:1.7b 1.4 GB    qwen3:4b 2.5 GB    qwen3:8b 5.2 GB
    qwen3:14b  9.3 GB    qwen3:30b 19 GB
  A model is counted as fitting when its size plus 2 GB (context and overhead,
  an estimate) is within the GPU memory.

Speech and the LLM do not have to fit together: the pipeline unloads the LLM
before speech-to-text starts, so the larger of the two decides.
"""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

# (model, download size in GB). Ordered small to large.
LLM_MODELS: tuple[tuple[str, float], ...] = (
    ("qwen3:1.7b", 1.4),
    ("qwen3:4b", 2.5),
    ("qwen3:8b", 5.2),
    ("qwen3:14b", 9.3),
    ("qwen3:30b", 19.0),
)
LLM_OVERHEAD_GB = 2.0
# The everyday model (titles, client detection, translation) is called many
# times per meeting; past this size it only gets slower, not noticeably better.
GENERAL_MODEL_CAP = "qwen3:8b"
# Part of an Apple Silicon machine's shared memory that Ollama can use for a
# model while the rest of the system keeps running. An estimate.
APPLE_MEMORY_SHARE = 0.6

SPEECH_FLOAT16_GB = 4.3
SPEECH_INT8_GB = 2.5
SPEECH_HEADROOM_GB = 1.0

# Disk needed by a local install, in GB.
LOCAL_PACKAGES_GB = 8.5      # measured size of the environment with the "local" extra
SPEECH_LARGE_V3_GB = 3.0
SPEECH_SMALL_GB = 0.5
NEMOTRON_GB = 0.5


@dataclass(frozen=True)
class Hardware:
    system: str                 # "linux" | "darwin" | "win32"
    nvidia_vram_gb: float       # 0.0 without an NVIDIA GPU
    gpu_name: str
    ram_gb: float               # 0.0 when it could not be read
    apple_silicon: bool
    free_disk_gb: float
    macos_major: int = 0        # 0 when not macOS or unknown

    @property
    def llm_memory_gb(self) -> float:
        """Memory an Ollama model can count on being accelerated in."""
        if self.nvidia_vram_gb:
            return self.nvidia_vram_gb
        if self.apple_silicon:
            return self.ram_gb * APPLE_MEMORY_SHARE
        return 0.0


@dataclass(frozen=True)
class Recommendation:
    mode: str                               # "local" | "cloud"
    reasons: tuple[str, ...]
    # Local settings; filled in even when mode is "cloud" if local could run at all.
    local_possible: bool = False
    # Why the local packages cannot be installed here at all; "" when they can.
    local_blocker: str = ""
    speech_model: str = ""
    speech_device: str = ""
    speech_compute: str = ""
    speakers_backend: str = ""
    speakers_device: str = ""
    llm_model: str = ""
    summary_model: str = ""                 # "" = same as llm_model
    download_gb: float = 0.0
    notes: tuple[str, ...] = field(default_factory=tuple)


def _nvidia() -> tuple[float, str]:
    if not shutil.which("nvidia-smi"):
        return 0.0, ""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,name", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return 0.0, ""
    best = (0.0, "")
    for line in out.stdout.splitlines():
        mem, _, name = line.partition(",")
        try:
            gb = float(mem.strip()) / 1024.0
        except ValueError:
            continue
        if gb > best[0]:
            best = (gb, name.strip())
    return best


def _ram_gb() -> float:
    try:
        if sys.platform.startswith("linux"):
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024.0 / 1024.0
        elif sys.platform == "darwin":
            return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) / 1024.0 ** 3
        elif sys.platform == "win32":
            import ctypes

            class _Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in ("total", "avail", "total_page", "avail_page", "total_virtual", "avail_virtual", "avail_ext")
                ]

            status = _Status()
            status.length = ctypes.sizeof(_Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.total / 1024.0 ** 3
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return 0.0


def detect(install_dir: Path | None = None) -> Hardware:
    vram, name = _nvidia()
    system = "linux" if sys.platform.startswith("linux") else sys.platform
    try:
        free = shutil.disk_usage(install_dir or Path.home()).free / 1024.0 ** 3
    except OSError:
        free = 0.0
    return Hardware(
        system=system,
        nvidia_vram_gb=vram,
        gpu_name=name,
        ram_gb=_ram_gb(),
        apple_silicon=system == "darwin" and platform.machine() == "arm64",
        free_disk_gb=free,
        macos_major=_macos_major() if system == "darwin" else 0,
    )


def _macos_major() -> int:
    try:
        return int(platform.mac_ver()[0].split(".")[0])
    except (ValueError, IndexError):
        return 0


# The local packages have no builds for these machines (checked against the
# locked versions: torch 2.8 has no Intel Mac wheel, onnxruntime 1.25 needs macOS 14).
MIN_MACOS_FOR_LOCAL = 14


def local_blocker(hw: Hardware) -> str:
    if hw.system != "darwin":
        return ""
    if not hw.apple_silicon:
        return "the local model packages are not built for Intel Macs"
    if 0 < hw.macos_major < MIN_MACOS_FOR_LOCAL:
        return f"the local model packages need macOS {MIN_MACOS_FOR_LOCAL} or newer (this is macOS {hw.macos_major})"
    return ""


def _largest_llm(memory_gb: float, cap: str | None = None) -> str:
    """Largest model whose size plus overhead fits in `memory_gb`; "" if none."""
    best = ""
    for name, size in LLM_MODELS:
        if size + LLM_OVERHEAD_GB <= memory_gb:
            best = name
        if name == cap:
            break
    return best


def _size(model: str) -> float:
    return dict(LLM_MODELS).get(model, 0.0)


def recommend(hw: Hardware) -> Recommendation:
    reasons: list[str] = []
    notes: list[str] = []

    # --- speech
    if hw.nvidia_vram_gb >= SPEECH_FLOAT16_GB + SPEECH_HEADROOM_GB:
        speech = ("large-v3", "cuda", "float16", SPEECH_LARGE_V3_GB)
    elif hw.nvidia_vram_gb >= SPEECH_INT8_GB + SPEECH_HEADROOM_GB:
        speech = ("large-v3", "cuda", "int8_float16", SPEECH_LARGE_V3_GB)
    else:
        speech = ("small", "cpu", "int8", SPEECH_SMALL_GB)
        notes.append(
            "Speech-to-text runs on the CPU with the small model: slower, and weaker on languages other "
            "than English. A hosted service ([transcription] backend) gives better transcripts on this machine."
        )

    # --- speakers
    # Speaker models run on torch. Only the Linux torch build from PyPI has CUDA;
    # on Windows and macOS they run on the CPU, which is fast enough for ECAPA.
    if hw.system == "linux" and hw.nvidia_vram_gb >= 8.0:
        speakers = ("nemotron", "cuda", NEMOTRON_GB)
    else:
        speakers = ("ecapa", "cuda" if hw.system == "linux" and hw.nvidia_vram_gb >= 4.0 else "cpu", 0.1)

    # --- LLM
    memory = hw.llm_memory_gb
    general = _largest_llm(memory, cap=GENERAL_MODEL_CAP)
    summary = _largest_llm(memory)
    if summary == general:
        summary = ""

    blocker = local_blocker(hw)
    local_possible = bool(general) and not blocker
    download = LOCAL_PACKAGES_GB + speech[3] + speakers[2] + _size(general) + _size(summary)

    if hw.nvidia_vram_gb:
        reasons.append(f"NVIDIA GPU with {hw.nvidia_vram_gb:.0f} GB ({hw.gpu_name})")
    elif hw.apple_silicon:
        reasons.append(f"Apple Silicon with {hw.ram_gb:.0f} GB of memory; about {memory:.0f} GB usable for a model")
    else:
        reasons.append("no NVIDIA GPU and not Apple Silicon")

    if blocker:
        reasons.append(blocker)
        mode = "cloud"
    elif not local_possible:
        reasons.append("not enough GPU memory for a local LLM (the smallest needs about 3.4 GB)")
        mode = "cloud"
    elif hw.free_disk_gb and hw.free_disk_gb < download + 5.0:
        reasons.append(f"a local install downloads about {download:.0f} GB and only {hw.free_disk_gb:.0f} GB of disk is free")
        mode = "cloud"
    else:
        mode = "local"

    return Recommendation(
        mode=mode,
        reasons=tuple(reasons),
        local_possible=local_possible,
        local_blocker=blocker,
        speech_model=speech[0], speech_device=speech[1], speech_compute=speech[2],
        speakers_backend=speakers[0], speakers_device=speakers[1],
        llm_model=general, summary_model=summary,
        download_gb=download if local_possible else 0.0,
        notes=tuple(notes),
    )


def describe(hw: Hardware, rec: Recommendation) -> str:
    lines = [
        f"This machine: {hw.system}, " + "; ".join(rec.reasons) + f"; {hw.ram_gb:.0f} GB RAM; {hw.free_disk_gb:.0f} GB disk free",
        f"Recommended mode: {rec.mode}",
    ]
    if rec.local_possible:
        lines += [
            "Local settings that fit:",
            f"  speech-to-text  {rec.speech_model} on {rec.speech_device} ({rec.speech_compute})",
            f"  speakers        {rec.speakers_backend} on {rec.speakers_device}",
            f"  LLM             {rec.llm_model} ({_size(rec.llm_model):.1f} GB)",
        ]
        if rec.summary_model:
            lines.append(f"  LLM, summaries  {rec.summary_model} ({_size(rec.summary_model):.1f} GB)")
        lines.append(f"  downloads       about {rec.download_gb:.0f} GB in total (packages and models)")
    lines += [f"Note: {n}" for n in rec.notes]
    if rec.mode == "cloud":
        lines.append("Cloud mode needs an API key and sends meeting audio and text to the service you choose.")
    return "\n".join(lines)
