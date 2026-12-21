# Meeting summarizer — research notes for further improvements

Snapshot of viable upgrades beyond the current stack (faster-whisper `large-v3` + MMS
forced-align ONNX/CUDA + silero-VAD + SpeechBrain ECAPA-TDNN + qwen3:8b naming +
glossary + hallucination filter).

## 1. ASR upgrades (transcription accuracy)

### Drop-in replacements
- **insanely-fast-whisper** — same Whisper weights, +Flash Attention 2, ~2-3x faster.
  Worth testing on a 1h meeting.
- **NVIDIA Parakeet TDT 1.1B** (English only) — real-time on RTX 3090, very high WER on
  enterprise speech. Drop our Bosnian capability though.
- **NVIDIA Canary 1B-v2** — multilingual (~100 langs) including Bosnian, strong on
  code-switching. Heavy NeMo dep.
- **SeamlessM4T-v2** (Meta) — multilingual ASR + translation in one. Good for a Bosnian
  speaker who occasionally code-switches to English/German.

### LLM-based ASR
- **Qwen2.5-Audio 7B** — audio LLM, can answer arbitrary questions about audio
  ("who said what about the pricing?"), not just transcribe. Slower but qualitatively
  different output.

### Whisper-specific knobs we already use
- `initial_prompt` biased toward known names + glossary terms (LIVE)
- `condition_on_previous_text=True` (LIVE)
- temperature schedule `[0, 0.2, 0.4, 0.6, 0.8, 1.0]` for fallback (LIVE)
- `compression_ratio_threshold=2.4` (LIVE — filters repeat loops)
- `no_speech_threshold=0.6` (LIVE)
- `hallucination_silence_threshold=2.0` (LIVE)

### Whisper-specific knobs to try
- `repetition_penalty` (CTranslate2) — bump to 1.05 to discourage loops
- `log_prob_threshold=-1.0` (LIVE) — could go to -0.8 for stricter filtering
- `prompt_reset_on_temperature` — already implicit
- Keep VAD on but tune silero threshold lower (0.3) for very quiet meeting audio

## 2. Diarization upgrades (who said what)

Current: silero-VAD → ECAPA-TDNN embeddings → cosine agglomerative clustering
+ per-word reassignment + smoothing. Works but ECAPA is mid by 2026 standards.

### Stronger speaker embedders (drop-in)
- **3D-Speaker / CAM++** (Alibaba, MIT) — ~20% relative improvement over ECAPA on VoxSRC
  benchmarks. Available via `modelscope`.
- **WeSpeaker ResNet152-LM** — bigger ResNet, similar gain. Self-contained pip package.
- **NeMo TitaNet-L** — NVIDIA, strong. Heavy NeMo dep.
- **Resemblyzer** — lighter, weaker than ECAPA. Skip.

### Diarization frameworks to consider
- **Diart** — online streaming diarization (real-time during recording)
- **Pyannote 3.1** — gold standard but gated (HF token + accept terms)
- **Reverb diarization** — Rev.ai's open model, MIT-licensed
- **VBx (BUT/JHU)** — Variational Bayesian clustering, beats agglomerative on long meetings

### Overlapping speech (the hardest case)
- Real fix: **source separation** before diarization. Models:
  - **SepFormer / Mossformer2 / TF-GridNet** — speech separation specifically
  - **Demucs / HTDemucs** — voice/music separation, sometimes used for vocals isolation
- Workflow: separate stereo monitor channel into N clean voices → diarize each → merge.
  Works when stereo recording is available (which is now the daemon default).

## 3. Word-level alignment (timestamp accuracy)

Current: MMS forced-aligner ONNX/CUDA, segment-by-segment.

### Alternatives
- **WhisperX `align()`** — uses `WAV2VEC2_ASR_LARGE_LV60K_960H` for English, language-specific
  models for others. Marginally better English alignment than MMS.
- **whisper-timestamped** — alternative timestamp approach via DTW. CPU only, slower.
- **CTC-segmentation** — classic forced alignment. Slower.

MMS is good enough; only swap if accuracy issues persist.

## 4. Audio pre-processing (cleaner input → better everything)

Pre-process MP3 before any model touches it:

- **Loudness normalize**: `ffmpeg -af loudnorm=I=-16:LRA=11:TP=-1.5`
- **Noise suppression**: **DeepFilterNet 3** (CPU/GPU, real-time, MIT) — kills background hum
- **High-pass filter**: `ffmpeg -af highpass=f=80` — removes rumble below 80Hz
- **De-essing / de-popping**: optional polish
- **Silence-trim leading/trailing**

Particularly impactful for low-bitrate input like the otter.ai exports at 24kbps.

## 5. Post-processing / proofreading

### Glossary substitution (LIVE)
JSON dict at `~/.local/share/meeting_summarizer/glossary.json`. Word-boundary regex
with case preservation. CLI: `voices glossary add WRONG RIGHT`.

### LLM proofread pass (NOT LIVE — todo)
After glossary, run qwen3:8b on the transcript with prompt:

> Fix obvious mis-transcriptions of names and technical terms. Preserve everything else
> verbatim including filler words ("um", "yeah") and grammatical mistakes. Known names:
> {voice_library_names}. Known terms: {glossary_rhs}.

Risk: LLM may "improve" grammar, removing the user's actual speech patterns. Use
temperature 0.0 + low top_p, or skip if accuracy of original transcript matters more
than name correction.

### MaskedLM correction (cheaper alternative)
RoBERTa-style model fills `<mask>` tokens. Useful for fixing typos in proper nouns
context-aware. Lighter than full LLM proofread.

## 6. Performance optimizations

- **Ollama keep-alive**: set `OLLAMA_KEEP_ALIVE=10m` so qwen3:8b stays warm between
  meetings → naming step drops from 27s to ~2s.
- **Warm whisper model**: pre-load on daemon start instead of per-meeting (currently we
  load+unload to keep VRAM available; may need to reconsider for short meetings).
- **Batch alignment**: instead of 1 segment at a time, batch 4-8 segments per emission
  call. ONNX runtime supports this natively.

## 7. Niche features that compound

### Calendar event metadata
If the meeting was triggered by a calendar event (gnome-calendar / google-calendar /
ICS), embed:
- meeting type (1:1, standup, demo, planning)
- linked Jira / GitHub URLs from invite description
- attendees from invite (auto-populate `attendees.md`)

### Audio bookmarks during recording
Second hotkey (Ctrl+Alt+B) marks "this matters" → `bookmarks.json` with timestamp.
Useful for marking action items live.

### Per-speaker analytics (free)
- talk-time
- turn count
- interrupt count (turns that overlap previous speaker's last second)
- avg utterance length
Data is in diarization output; render as `analytics.md` + a tiny SVG bar chart.

### Cross-meeting search
SQLite + sentence-transformers embeddings of every paragraph. CLI:

```
meeting-summarizer search "S3 quotas"
```

Returns matching paragraphs across all meetings with timestamps + speakers.

### Topic graph (the killer one — ties to organizer4 concept.md)
Pipe each transcript into qwen3:8b with the existing concept.md prompt → emits
topic/task nodes with proof quotes → merges into a global graph DB (SQLite).
Over months becomes a queryable map of decisions, projects, people across all
meetings. Closes the loop on the original organizer4 vision.

## 8. Things NOT worth doing (yet)

- **Full pyannote** — gated, loses the no-token feature.
- **Cloud APIs** (Otter, Deepgram, AssemblyAI) — defeats local-only goal.
- **NVIDIA Riva** — server-grade, overkill for solo use.
- **Streaming/online transcription** — current architecture is offline (post-meeting).
  Real-time would need significant rework with no clear gain for the use case.

## 9. Known mistranscriptions belong in the glossary

The glossary starts empty; add entries with `meeting-summarizer glossary add WRONG RIGHT`.
Common patterns to expect:
- Product and project names heard as ordinary words
- Personal names that whisper anglicizes
