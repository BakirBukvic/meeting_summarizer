from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config

log = logging.getLogger(__name__)


@dataclass
class SpeakerTurn:
    start: float
    end: float
    speaker: str


@dataclass
class ClusterInfo:
    label: str
    embedding: list[float]
    sample_window: tuple[float, float]
    side: str | None = None


@dataclass
class DiarizationResult:
    turns: list[SpeakerTurn] = field(default_factory=list)
    clusters: list[ClusterInfo] = field(default_factory=list)


def _load_audio(path: Path):
    """Returns (mono16k float32, stereo16k float32 (n,2) or None, sr)."""
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    stereo = data if data.shape[1] == 2 else None
    mono = data.mean(axis=1)
    if sr != 16000:
        import torch
        import torchaudio.functional as AF

        t = torch.from_numpy(mono).unsqueeze(0)
        t = AF.resample(t, sr, 16000)
        mono = t.squeeze(0).numpy()
        if stereo is not None:
            ts = torch.from_numpy(stereo.T)
            ts = AF.resample(ts, sr, 16000)
            stereo = ts.T.numpy()
        sr = 16000
    return (
        np.ascontiguousarray(mono, dtype=np.float32),
        (np.ascontiguousarray(stereo, dtype=np.float32) if stereo is not None else None),
        sr,
    )


def _vad_segments(wav, sr: int) -> list[tuple[float, float]]:
    from silero_vad import get_speech_timestamps, load_silero_vad
    import torch

    model = load_silero_vad()
    audio_tensor = torch.from_numpy(wav)
    ts = get_speech_timestamps(
        audio_tensor,
        model,
        sampling_rate=sr,
        min_speech_duration_ms=300,
        min_silence_duration_ms=200,
        speech_pad_ms=100,
        threshold=0.4,
    )
    return [(t["start"] / sr, t["end"] / sr) for t in ts]


def _split_long(segments: list[tuple[float, float]], max_len: float = 4.0) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for s, e in segments:
        cur = s
        while e - cur > max_len:
            out.append((cur, cur + max_len))
            cur += max_len
        if e - cur > 0.4:
            out.append((cur, e))
    return out


def _embed(wav, sr: int, segments: list[tuple[float, float]], cfg: Config):
    import numpy as np
    import torch
    from speechbrain.inference.speaker import EncoderClassifier

    if cfg.diarization_device.startswith("cuda") and torch.cuda.is_available():
        device = "cuda:0" if cfg.diarization_device == "cuda" else cfg.diarization_device
    else:
        device = "cpu"
    classifier = EncoderClassifier.from_hparams(
        source=cfg.speaker_embedding_model,
        run_opts={"device": device},
        savedir=str(cfg.cache_dir / "speechbrain" / cfg.speaker_embedding_model.replace("/", "_")),
    )

    embs = np.zeros((len(segments), 192), dtype=np.float32)
    for i, (s, e) in enumerate(segments):
        a = int(s * sr)
        b = int(e * sr)
        clip = wav[a:b]
        if clip.shape[0] < sr // 2:
            continue
        with torch.no_grad():
            t = torch.from_numpy(clip).unsqueeze(0).to(device)
            emb = classifier.encode_batch(t).squeeze().cpu().numpy()
        n = float(np.linalg.norm(emb))
        embs[i] = emb / (n + 1e-9)
    return embs


def _cluster(embs, num_speakers: str | int, force_min: int = 1):
    import numpy as np
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score

    if len(embs) == 0:
        return np.array([], dtype=int)
    if len(embs) == 1:
        return np.array([0], dtype=int)

    if isinstance(num_speakers, int) or (isinstance(num_speakers, str) and num_speakers.isdigit()):
        k = max(1, min(int(num_speakers), len(embs)))
        if k == 1:
            return np.zeros(len(embs), dtype=int)
        return AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(embs)

    best_k = max(1, force_min)
    best_score = -1.0
    best_labels = np.zeros(len(embs), dtype=int)
    max_k = min(8, len(embs))
    start_k = max(2, force_min)
    for k in range(start_k, max_k + 1):
        labels = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(embs)
        try:
            score = silhouette_score(embs, labels, metric="cosine")
        except ValueError:
            continue
        if score > best_score:
            best_score = score
            best_k = k
            best_labels = labels
    if best_score < 0.08 and force_min <= 1:
        return np.zeros(len(embs), dtype=int)
    log.info("auto-selected %d speakers (silhouette=%.3f)", best_k, best_score)
    return best_labels


def _rms(x):
    import numpy as np
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x.astype("float64") ** 2)))


def _channel_dominance(stereo, sr: int, s: float, e: float, silence_rms: float) -> str | None:
    """'L' (mic / You), 'R' (monitor / Others), or None (silent)."""
    a = int(s * sr)
    b = int(e * sr)
    left = stereo[a:b, 0]
    right = stereo[a:b, 1]
    rl = _rms(left)
    rr = _rms(right)
    if max(rl, rr) < silence_rms:
        return None
    if rl > rr * 1.4:
        return "L"
    if rr > rl * 1.4:
        return "R"
    return "L" if rl > rr else "R"


def _pick_sample_window(segs: list[tuple[float, float]], cluster_idx: list[int], min_len: float = 4.0, max_len: float = 12.0) -> tuple[float, float]:
    """Pick the longest contiguous run of segments belonging to this cluster as the representative clip."""
    if not cluster_idx:
        return (0.0, 0.0)
    runs: list[list[int]] = [[cluster_idx[0]]]
    for i in cluster_idx[1:]:
        if i == runs[-1][-1] + 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    runs.sort(key=lambda r: sum(segs[i][1] - segs[i][0] for i in r), reverse=True)
    best = runs[0]
    s = segs[best[0]][0]
    e = segs[best[-1]][1]
    if e - s > max_len:
        e = s + max_len
    if e - s < min_len and best[0] > 0:
        s = max(0.0, e - min_len)
    return (s, e)


def _mean_embedding(embs, positions: list[int]) -> list[float] | None:
    import numpy as np

    valid = [i for i in positions if (embs[i] != 0).any()]
    if not valid:
        return None
    mean = embs[valid].mean(axis=0)
    n = float(np.linalg.norm(mean))
    return (mean / (n + 1e-9)).tolist()


def _merge_turns(turns: list[SpeakerTurn], gap: float = 0.6) -> list[SpeakerTurn]:
    merged: list[SpeakerTurn] = []
    for t in turns:
        if merged and merged[-1].speaker == t.speaker and t.start - merged[-1].end < gap:
            merged[-1] = SpeakerTurn(merged[-1].start, t.end, t.speaker)
        else:
            merged.append(t)
    return merged


def _remote_num_speakers(cfg: Config, has_you: bool) -> str | int:
    if isinstance(cfg.num_speakers, str) and cfg.num_speakers.isdigit():
        total = int(cfg.num_speakers)
        return max(1, total - 1) if has_you else max(1, total)
    return cfg.num_speakers


def _nearest_label(i: int, labels: list[str | None]) -> str:
    labelled = [(j, label) for j, label in enumerate(labels) if label]
    if not labelled:
        return "Speaker 1"
    return min(labelled, key=lambda item: abs(item[0] - i))[1] or "Speaker 1"


def _diarize_stereo_channels(mono, stereo, sr: int, cfg: Config) -> DiarizationResult:
    """Channel-aware diarization for daemon recordings.

    The recorder writes mic to L and monitor/system audio to R. Keep that separation:
    label left-dominant windows as You, and cluster only right-channel audio for remote
    speakers. This avoids ECAPA embeddings of the mixed mono signal.
    """
    import numpy as np

    log.info("running silero VAD on stereo mix")
    raw_segs = _vad_segments(mono, sr)
    if not raw_segs:
        log.warning("VAD found no speech")
        return DiarizationResult()
    segs = _split_long(raw_segs, max_len=2.0)

    sides = [_channel_dominance(stereo, sr, s, e, cfg.channel_silence_rms) for s, e in segs]
    left_idx = [i for i, side in enumerate(sides) if side == "L"]
    right_idx = [i for i, side in enumerate(sides) if side == "R"]
    labels: list[str | None] = [None] * len(segs)
    cluster_infos: list[ClusterInfo] = []

    left = np.ascontiguousarray(stereo[:, 0], dtype=np.float32)
    right = np.ascontiguousarray(stereo[:, 1], dtype=np.float32)

    if left_idx:
        for i in left_idx:
            labels[i] = "You"
        left_segs = [segs[i] for i in left_idx]
        log.info("embedding %d left-channel windows as You", len(left_segs))
        left_embs = _embed(left, sr, left_segs, cfg)
        mean = _mean_embedding(left_embs, list(range(len(left_segs))))
        if mean is not None:
            win = _pick_sample_window(segs, left_idx, min_len=cfg.voice_clip_seconds * 0.5, max_len=cfg.voice_clip_seconds)
            cluster_infos.append(ClusterInfo(label="You", embedding=mean, sample_window=win, side="L"))

    if right_idx:
        right_segs = [segs[i] for i in right_idx]
        if cfg.diarize_mode.lower().strip() == "channel":
            for i in right_idx:
                labels[i] = "Other 1" if left_idx else "Speaker 1"
            log.info("channel diarization: right channel kept as one remote speaker")
        else:
            log.info("embedding %d right-channel windows for remote speaker clustering", len(right_segs))
            right_embs = _embed(right, sr, right_segs, cfg)
            valid_pos = [i for i in range(len(right_segs)) if (right_embs[i] != 0).any()]
            if not valid_pos:
                log.warning("no valid right-channel embeddings; keeping monitor side as one speaker")
                for i in right_idx:
                    labels[i] = "Other 1" if left_idx else "Speaker 1"
            else:
                valid_embs = right_embs[valid_pos]
                labels_valid = _cluster(valid_embs, _remote_num_speakers(cfg, bool(left_idx)), force_min=1)
                cluster_ids = [-1] * len(right_segs)
                for pos, cluster_id in zip(valid_pos, labels_valid):
                    cluster_ids[pos] = int(cluster_id)
                for pos in range(len(cluster_ids)):
                    if cluster_ids[pos] != -1:
                        continue
                    nearest = min(valid_pos, key=lambda j: abs(j - pos))
                    cluster_ids[pos] = cluster_ids[nearest]

                counts: dict[int, int] = {}
                for cluster_id in cluster_ids:
                    counts[cluster_id] = counts.get(cluster_id, 0) + 1
                remote_names = {
                    cluster_id: (f"Other {n}" if left_idx else f"Speaker {n}")
                    for n, cluster_id in enumerate(sorted(counts, key=lambda cid: -counts[cid]), start=1)
                }
                for pos, seg_i in enumerate(right_idx):
                    labels[seg_i] = remote_names[cluster_ids[pos]]

                for cluster_id, label in remote_names.items():
                    pos_in_cluster = [pos for pos, cid in enumerate(cluster_ids) if cid == cluster_id]
                    mean = _mean_embedding(right_embs, pos_in_cluster)
                    if mean is None:
                        continue
                    seg_idx = [right_idx[pos] for pos in pos_in_cluster]
                    win = _pick_sample_window(segs, seg_idx, min_len=cfg.voice_clip_seconds * 0.5, max_len=cfg.voice_clip_seconds)
                    cluster_infos.append(ClusterInfo(label=label, embedding=mean, sample_window=win, side="R"))

    for i, label in enumerate(labels):
        if label is None:
            labels[i] = _nearest_label(i, labels)

    turns = [SpeakerTurn(s, e, labels[i] or "Speaker 1") for i, (s, e) in enumerate(segs)]
    return DiarizationResult(turns=_merge_turns(turns), clusters=cluster_infos)


def diarize_local(audio_path: Path, cfg: Config) -> DiarizationResult | None:
    import numpy as np

    if not cfg.enable_diarization:
        return None

    log.info("loading audio for diarization: %s", audio_path)
    mono, stereo, sr = _load_audio(audio_path)
    mode = cfg.diarize_mode.lower().strip()
    if stereo is not None and mode in {"channel", "channel+embeddings"}:
        log.info("channel-aware diarization mode=%s", mode)
        return _diarize_stereo_channels(mono, stereo, sr, cfg)

    log.info("running silero VAD")
    raw_segs = _vad_segments(mono, sr)
    if not raw_segs:
        log.warning("VAD found no speech")
        return DiarizationResult()
    # Smaller windows = finer turn boundaries when speakers swap quickly.
    segs = _split_long(raw_segs, max_len=2.0)

    # Channel-side prior: which side of the stereo mix dominates each segment.
    sides: list[str | None] = []
    if stereo is not None:
        for s, e in segs:
            sides.append(_channel_dominance(stereo, sr, s, e, cfg.channel_silence_rms))
    else:
        sides = [None] * len(segs)

    # Always embed every segment for clustering (the strongest signal for "different humans").
    log.info("embedding %d windows", len(segs))
    embs_all = _embed(mono, sr, segs, cfg)

    valid_mask = (embs_all != 0).any(axis=1)
    if not valid_mask.any():
        log.warning("no valid embeddings; aborting diarization")
        return DiarizationResult()
    embs = embs_all[valid_mask]
    valid_idx = [i for i, v in enumerate(valid_mask) if v]

    # If both channels carry speech, force at least 2 clusters.
    has_left = any(x == "L" for x in sides)
    has_right = any(x == "R" for x in sides)
    force_min = 2 if (has_left and has_right) else 1

    log.info("clustering (force_min=%d)", force_min)
    labels_valid = _cluster(embs, cfg.num_speakers, force_min=force_min)

    # Map cluster labels back to ALL segments (zero-embedding rows borrow the nearest valid neighbor).
    labels = [-1] * len(segs)
    for vi, gi in enumerate(valid_idx):
        labels[gi] = int(labels_valid[vi])
    for i in range(len(segs)):
        if labels[i] != -1:
            continue
        nearest = min(valid_idx, key=lambda j: abs(j - i))
        labels[i] = labels[valid_idx.index(nearest)]
        labels[i] = int(labels_valid[valid_idx.index(nearest)])

    # Decide a friendly label per cluster using channel-side majority vote.
    clusters: dict[int, dict] = {}
    for i, lbl in enumerate(labels):
        c = clusters.setdefault(int(lbl), {"idx": [], "side_counts": {"L": 0, "R": 0}})
        c["idx"].append(i)
        if sides[i] in ("L", "R"):
            c["side_counts"][sides[i]] += 1

    you_cluster = None
    if has_left:
        # Pick the cluster with the highest L-share as "You" (only one).
        best = max(clusters.items(), key=lambda kv: kv[1]["side_counts"]["L"] - kv[1]["side_counts"]["R"])
        if best[1]["side_counts"]["L"] > 0:
            you_cluster = best[0]

    others_index = 0
    label_map: dict[int, str] = {}
    for cid, c in sorted(clusters.items(), key=lambda kv: -len(kv[1]["idx"])):
        if cid == you_cluster:
            label_map[cid] = "You"
        else:
            others_index += 1
            label_map[cid] = f"Speaker {others_index + (1 if you_cluster is not None else 0)}" if you_cluster is None else f"Other {others_index}"

    # Build per-cluster info: mean embedding + representative window.
    cluster_infos: list[ClusterInfo] = []
    for cid, c in clusters.items():
        idx = c["idx"]
        valid_in_cluster = [i for i in idx if valid_mask[i]]
        if not valid_in_cluster:
            continue
        mean = embs_all[valid_in_cluster].mean(axis=0)
        n = float(np.linalg.norm(mean))
        mean = (mean / (n + 1e-9)).tolist()
        win = _pick_sample_window(segs, idx, min_len=cfg.voice_clip_seconds * 0.5, max_len=cfg.voice_clip_seconds)
        side_majority = max(c["side_counts"], key=c["side_counts"].get) if any(c["side_counts"].values()) else None
        cluster_infos.append(ClusterInfo(label=label_map[cid], embedding=mean, sample_window=win, side=side_majority))

    # Build turns.
    turns: list[SpeakerTurn] = []
    for (s, e), lbl in zip(segs, labels):
        turns.append(SpeakerTurn(s, e, label_map[int(lbl)]))

    return DiarizationResult(turns=_merge_turns(turns), clusters=cluster_infos)


def refine_with_words(audio_path: Path, diar: "DiarizationResult", words: list, cfg: Config, pad: float = 0.2, min_clip: float = 0.6) -> "DiarizationResult":
    """Re-assign whisper words to a diarization cluster — but only at strong, multi-word boundaries.

    Window-level clustering (the default before this call) is reliable: it sees ≥1s of clean
    audio per window. Per-word ECAPA on a single 0.6s clip of mono audio is noisy — running
    it everywhere causes single-word speaker flip-flops. We use it ONLY to refine at clear
    boundaries:
      - A word's per-word similarity must clearly prefer a non-default cluster (margin ≥ 0.08).
      - At least one neighbor within ±2 words must also prefer the same alternative.
    Otherwise, every word keeps the cluster its window-level turn said.
    """
    import numpy as np
    import torch
    from speechbrain.inference.speaker import EncoderClassifier

    if not diar.clusters or not words:
        return diar

    mono, stereo, sr = _load_audio(audio_path)
    if stereo is not None and any(c.side in {"L", "R"} for c in diar.clusters):
        log.info("skipping mono word-level ECAPA refinement for channel-aware diarization")
        return diar

    centroids = np.array([c.embedding for c in diar.clusters], dtype="float32")
    centroids = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-9)
    labels = [c.label for c in diar.clusters]

    if cfg.diarization_device.startswith("cuda") and torch.cuda.is_available():
        device = "cuda:0" if cfg.diarization_device == "cuda" else cfg.diarization_device
    else:
        device = "cpu"
    classifier = EncoderClassifier.from_hparams(
        source=cfg.speaker_embedding_model,
        run_opts={"device": device},
        savedir=str(cfg.cache_dir / "speechbrain" / cfg.speaker_embedding_model.replace("/", "_")),
    )

    # Build word clips, padded to a uniform length so we can batch.
    target_len = int(min_clip * sr) + int(2 * pad * sr)
    clips: list[np.ndarray] = []
    spans: list[tuple[float, float]] = []
    for w in words:
        s = max(0.0, w.start - pad)
        e = min(len(mono) / sr, w.end + pad)
        if e - s < min_clip:
            mid = (s + e) / 2.0
            s = max(0.0, mid - min_clip / 2.0)
            e = min(len(mono) / sr, s + min_clip)
        a = int(s * sr)
        b = int(e * sr)
        clip = mono[a:b]
        if clip.shape[0] < target_len:
            pad_len = target_len - clip.shape[0]
            clip = np.concatenate([clip, np.zeros(pad_len, dtype="float32")])
        else:
            clip = clip[:target_len]
        clips.append(clip)
        spans.append((float(w.start), float(w.end)))

    if not clips:
        return diar

    log.info("refining diarization at word level: %d words", len(clips))
    batch = torch.from_numpy(np.stack(clips)).to(device)
    chunks: list[np.ndarray] = []
    BATCH = 64
    with torch.no_grad():
        for i in range(0, batch.shape[0], BATCH):
            emb = classifier.encode_batch(batch[i : i + BATCH]).squeeze(1).cpu().numpy()
            chunks.append(emb)
    word_embs = np.concatenate(chunks, axis=0).astype("float32")
    word_embs = word_embs / (np.linalg.norm(word_embs, axis=1, keepdims=True) + 1e-9)

    sims = word_embs @ centroids.T  # (n_words, n_clusters)
    per_word_top = sims.argmax(axis=1)

    # Default each word to the cluster of the window-level turn that contains its midpoint.
    # That's the trustworthy signal; per-word ECAPA only overrides at multi-word boundaries.
    times = np.array([(s + e) / 2.0 for s, e in spans])
    label_to_cluster = {lbl: i for i, lbl in enumerate(labels)}
    original_turns = list(diar.turns)
    word_clusters = np.zeros(len(spans), dtype=int)
    for i, t in enumerate(times):
        # binary-search-ish linear scan (turns are sorted by time).
        cid = -1
        for turn in original_turns:
            if turn.start <= t <= turn.end:
                cid = label_to_cluster.get(turn.speaker, -1)
                break
            if turn.start > t:
                break
        if cid < 0:
            # Outside any turn: snap to nearest turn.
            best_turn = min(original_turns, key=lambda x: min(abs(x.start - t), abs(x.end - t)))
            cid = label_to_cluster.get(best_turn.speaker, 0)
        word_clusters[i] = cid

    # Override only at strong, MULTI-word boundaries: a word's per-word ECAPA must
    # (a) prefer a different cluster by margin ≥ 0.08, AND
    # (b) at least one neighbor within ±2 words must also prefer that same alternative.
    overrides_applied = 0
    for i in range(len(spans)):
        default = int(word_clusters[i])
        top = int(per_word_top[i])
        if top == default:
            continue
        margin = float(sims[i, top] - sims[i, default])
        if margin < 0.08:
            continue
        # Check neighbors: any of [i-2, i-1, i+1, i+2] also prefer `top`?
        agree = False
        for j in (i - 2, i - 1, i + 1, i + 2):
            if 0 <= j < len(spans) and int(per_word_top[j]) == top:
                jmargin = float(sims[j, top] - sims[j, int(word_clusters[j])])
                if jmargin >= 0.05:
                    agree = True
                    break
        if agree:
            word_clusters[i] = top
            overrides_applied += 1
    if overrides_applied:
        log.info("word-level overrides applied: %d", overrides_applied)

    # Build turns from consecutive same-cluster words.
    new_turns: list[SpeakerTurn] = []
    for (ws, we), cid in zip(spans, word_clusters):
        cid = int(cid)
        spk = labels[cid]
        if new_turns and new_turns[-1].speaker == spk and ws - new_turns[-1].end < 2.5:
            new_turns[-1] = SpeakerTurn(new_turns[-1].start, we, spk)
        else:
            new_turns.append(SpeakerTurn(ws, we, spk))
    diar.turns = new_turns
    return diar


def relabel_clusters(result: DiarizationResult, mapping: dict[str, str]) -> None:
    """Rename clusters in-place. mapping = {old_label: new_label}."""
    if not mapping:
        return
    for c in result.clusters:
        if c.label in mapping:
            c.label = mapping[c.label]
    for t in result.turns:
        if t.speaker in mapping:
            t.speaker = mapping[t.speaker]
