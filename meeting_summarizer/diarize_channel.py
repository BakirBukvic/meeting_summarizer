"""Speaker labels from the recording's two channels, with no ML model.

The recorder puts the microphone on the left channel and the computer's audio on
the right. For each transcript segment the louder channel decides: left = "You",
right = "Others". Needs only numpy and soundfile, so it works in an install
without the local speech models. It does not tell remote speakers apart and
does not recognize voices across meetings.
"""
from __future__ import annotations

import logging
from pathlib import Path

from .config import Config
from .diarize import DiarizationResult, SpeakerTurn, _channel_dominance

log = logging.getLogger(__name__)

YOU = "You"
OTHERS = "Others"


def diarize_channel(audio_path: Path, cfg: Config, segments) -> DiarizationResult | None:
    import soundfile as sf

    data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    if data.shape[1] < 2:
        log.warning("channel speaker labels need a stereo recording; %s is mono, so no speakers are labelled", audio_path.name)
        return None
    turns: list[SpeakerTurn] = []
    for seg in segments:
        if seg.end <= seg.start:
            continue
        side = _channel_dominance(data, sr, seg.start, seg.end, cfg.channel_silence_rms)
        if side is None:
            continue
        turns.append(SpeakerTurn(start=seg.start, end=seg.end, speaker=YOU if side == "L" else OTHERS))
    return DiarizationResult(turns=turns, clusters=[])
