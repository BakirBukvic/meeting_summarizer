"""Nemotron diarization, keeping the recorder's mic and monitor channels separate."""
from __future__ import annotations

import logging
import re
from pathlib import Path

from .config import Config
from .diarize import ClusterInfo, DiarizationResult, SpeakerTurn, _embed, _load_audio, _vad_segments

log = logging.getLogger(__name__)


def _model_turns(raw_segments, duration: float, remote: bool) -> list[SpeakerTurn]:
    """Convert NeMo's start/end/speaker records to the pipeline's turn format."""
    labels: dict[str, str] = {}
    parsed: list[tuple[float, float, str]] = []
    for record in raw_segments:
        if isinstance(record, str):
            fields = re.split(r"[\s,]+", record.strip())
        else:
            fields = list(record)
        if len(fields) != 3:
            raise ValueError(f"unexpected Nemotron segment: {record!r}")
        start, end = float(fields[0]), float(fields[1])
        if start < 0 or start >= duration or end <= start or end > duration + 0.1:
            raise ValueError(f"invalid Nemotron segment: {record!r}")
        parsed.append((start, min(end, duration), str(fields[2])))

    turns: list[SpeakerTurn] = []
    for start, end, key in sorted(parsed):
        if key not in labels:
            if len(labels) == 8:
                raise ValueError("Nemotron returned more than eight speakers")
            number = len(labels) + 1
            labels[key] = f"Other {number}" if remote else f"Speaker {number}"
        turns.append(SpeakerTurn(start, end, labels[key]))
    return turns


def _voice_clusters(audio, sr: int, turns: list[SpeakerTurn], side: str | None,
                    cfg: Config) -> list[ClusterInfo]:
    """Use ECAPA only for persistent voice identities, never speaker clustering."""
    import numpy as np

    by_label: dict[str, list[SpeakerTurn]] = {}
    for turn in turns:
        by_label.setdefault(turn.speaker, []).append(turn)

    windows: list[tuple[float, float]] = []
    owners: list[str] = []
    clips: dict[str, tuple[float, float]] = {}
    for label, speaker_turns in by_label.items():
        eligible = sorted(
            (turn for turn in speaker_turns if turn.end - turn.start >= 0.5),
            key=lambda turn: turn.end - turn.start,
            reverse=True,
        )[:3]
        if not eligible:
            log.warning("no voice embedding for %s: all turns shorter than 0.5 s", label)
            continue
        clips[label] = (eligible[0].start, min(eligible[0].end, eligible[0].start + cfg.voice_clip_seconds))
        for turn in eligible:
            windows.append((turn.start, min(turn.end, turn.start + cfg.voice_clip_seconds)))
            owners.append(label)

    if not windows:
        return []
    embeddings = _embed(audio, sr, windows, cfg)
    clusters: list[ClusterInfo] = []
    for label in by_label:
        vectors = [embeddings[i] for i, owner in enumerate(owners)
                   if owner == label and np.any(embeddings[i])]
        if not vectors:
            log.warning("no valid voice embedding for %s", label)
            continue
        mean = np.mean(vectors, axis=0)
        mean /= np.linalg.norm(mean) + 1e-9
        clusters.append(ClusterInfo(label, mean.tolist(), clips[label], side))
    return clusters


def _run_model(audio, sr: int, cfg: Config):
    import torch
    from nemo.collections.asr.models import SortformerEncLabelModel

    if cfg.nemotron_model.endswith(".nemo"):
        checkpoint = Path(cfg.nemotron_model).expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Nemotron checkpoint missing: {checkpoint}")
        model = SortformerEncLabelModel.restore_from(str(checkpoint), map_location="cpu")
    else:
        model = SortformerEncLabelModel.from_pretrained(cfg.nemotron_model)
    try:
        model.eval()
        model.to(cfg.diarization_device)
        modules = model.sortformer_modules
        modules.spkcache_len = 264
        modules.fifo_len = 40
        modules.chunk_len = 340
        modules.chunk_right_context = 40
        modules.spkcache_update_period = 340
        model._check_streaming_parameters()
        with torch.inference_mode():
            predicted = model.diarize(audio=[audio], batch_size=1, sample_rate=sr)
        if len(predicted) != 1:
            raise ValueError(f"Nemotron returned {len(predicted)} recordings for one input")
        return predicted[0]
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def diarize_nemotron(audio_path: Path, cfg: Config) -> DiarizationResult:
    import numpy as np

    if str(cfg.num_speakers).lower() != "auto":
        raise ValueError("Nemotron does not support MS_NUM_SPEAKERS; set it to auto")

    mono, stereo, sr = _load_audio(audio_path)
    remote = stereo is not None
    model_audio = np.ascontiguousarray(stereo[:, 1] if remote else mono, dtype=np.float32)
    mic_audio = np.ascontiguousarray(stereo[:, 0], dtype=np.float32) if remote else None
    duration = len(model_audio) / sr

    mic_turns = (
        [SpeakerTurn(start, end, "You") for start, end in _vad_segments(mic_audio, sr)]
        if mic_audio is not None else []
    )

    model_turns: list[SpeakerTurn] = []
    if model_audio.size and np.any(model_audio):
        model_turns = _model_turns(_run_model(model_audio, sr, cfg), duration, remote)

    clusters: list[ClusterInfo] = []
    if mic_turns and mic_audio is not None:
        clusters.extend(_voice_clusters(mic_audio, sr, mic_turns, "L", cfg))
    if model_turns:
        clusters.extend(_voice_clusters(model_audio, sr, model_turns, "R" if remote else None, cfg))

    turns = sorted([*mic_turns, *model_turns], key=lambda turn: (turn.start, turn.end))
    log.info("Nemotron: %d turns, %d speakers", len(turns), len({turn.speaker for turn in turns}))
    return DiarizationResult(turns=turns, clusters=clusters)
