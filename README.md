# meeting_summarizer

Records your meetings with a hotkey, turns them into transcripts with speaker
names, and files each one in a folder per client. A hidden daemon, no window.

Two ways to run it:

| | `mode = "local"` | `mode = "cloud"` |
|---|---|---|
| Speech to text | Whisper on this machine | OpenAI-style service or ElevenLabs |
| Speakers | recognized by voice, remembered across meetings | microphone = "You", computer sound = "Others" |
| LLM (titles, client, translation, notes) | Ollama on this machine | OpenAI, OpenRouter, or any OpenAI-style server |
| Needs | a capable machine (an NVIDIA GPU for the defaults), several GB of models | an API key; meeting audio and text leave the machine |
| Install size | several GB | small |

The two can be mixed: every part (speech, speakers, each LLM task) is set
separately in `config.toml`.

## What it does

1. A hotkey (default `Ctrl+Alt+R`) starts and stops recording; `Ctrl+Alt+P` pauses.
2. It records your microphone on the left channel and the computer's sound on the right.
3. Screenshots you take while recording are added to the meeting.
4. On stop it transcribes, labels speakers, reads text from screenshots, asks the
   LLM for a title and the client, and writes:
   ```
   <meetings folder>/<client>/<title>_<lang>_<YYYY-MM-DD>__<client>/
     recording.flac
     transcript.md
     transcript.redacted.md      # small talk removed (optional)
     meeting_summary.md, meeting_tasks.md, meeting_topics.md   # optional
     attendees.md
     meta.json
     screenshot-*.png
   ```

## Install

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and `ffmpeg`. Reading text
from screenshots also needs `tesseract`.

```bash
git clone <this repository> && cd meeting_summarizer
./scripts/install.sh            # Linux, macOS
.\scripts\install.ps1           # Windows (PowerShell)
```

The script looks at your GPU memory, RAM and free disk, recommends local or
cloud with models that fit, writes your settings file and runs a self-check.
It installs only into this folder's `.venv` and your user config folder. It
never uses `sudo` or installs system packages, asks before the large local
download, and stops if less than 15 GB of disk is free.

By hand it is the same steps:

```bash
uv sync                               # base (cloud mode); add --extra local for local mode
uv run meeting-summarizer init        # recommends, asks, writes config.toml
uv run meeting-summarizer doctor      # checks everything this setup needs
uv run meeting-summarizer daemon      # start (foreground)
uv run meeting-summarizer autostart install   # or: start at every login
```

Local mode also needs [Ollama](https://ollama.com) with the recommended models
pulled; `init` prints the exact `ollama pull` commands. Cloud mode needs
`OPENAI_API_KEY` (and `ELEVENLABS_API_KEY` if you chose ElevenLabs) in the
environment.

### Which models fit your machine

`meeting-summarizer recommend` prints this for your hardware; `init` writes it
into your settings.

| NVIDIA GPU memory | Speech-to-text | Speakers | LLM | LLM for summaries |
|---|---|---|---|---|
| 22 GB or more | `large-v3`, float16 | nemotron (Linux) | `qwen3:8b` | `qwen3:30b` |
| 12 to 21 GB | `large-v3`, float16 | nemotron (Linux) | `qwen3:8b` | `qwen3:14b` |
| 8 to 11 GB | `large-v3`, float16 | nemotron (Linux) | `qwen3:8b` | same |
| 6 to 7 GB | `large-v3`, float16 | ecapa | `qwen3:4b` | same |
| 4 to 5 GB | `large-v3`, int8 | ecapa | `qwen3:1.7b` | same |
| under 4 GB, or no GPU | cloud mode | | | |

- Speech: `large-v3` peaks at 4.3 GB of GPU memory in float16 and 2.5 GB in
  int8 (measured on an RTX 3090, beam 8).
- LLM: a model counts as fitting when its download size plus 2 GB is within the
  GPU memory. Sizes: `qwen3:1.7b` 1.4 GB, `qwen3:4b` 2.5 GB, `qwen3:8b` 5.2 GB,
  `qwen3:14b` 9.3 GB, `qwen3:30b` 19 GB.
- The two never load together: the LLM is unloaded before speech-to-text
  starts, so the larger of the two decides.
- Apple Silicon: the LLM runs on the GPU through Ollama, sized to about 60 % of
  the machine's memory. Speech-to-text has no Apple GPU support and runs on the
  CPU with the `small` model; a hosted speech service gives better transcripts.
- Any model name can be set by hand in `config.toml`; the table is a starting point.

### Per operating system

| | Linux | macOS | Windows |
|---|---|---|---|
| Status | used daily | written and dependency-checked, **not yet run on a Mac** | written and dependency-checked, **not yet run on Windows** |
| Cloud mode | yes | yes, Apple Silicon and Intel | yes |
| Local mode | yes | Apple Silicon with macOS 14 or newer; **not on Intel Macs** | yes |
| Local speech-to-text on GPU | NVIDIA | no (CPU) | NVIDIA |
| Local speaker models | GPU | CPU | CPU |
| Local LLM (Ollama) | GPU | GPU | GPU |
| Microphone + computer sound | found automatically (PulseAudio / PipeWire, needs `pactl`) | name both in `[audio]`; computer sound needs a loopback audio device | name both in `[audio]`; computer sound needs "Stereo Mix" or a virtual audio cable |
| Extra system packages | `ffmpeg`, `pactl`, a C compiler (one dependency is compiled) | `ffmpeg` | `ffmpeg` |
| Start at login | systemd user service | launchd agent | Startup folder |

The dependency check behind this table: every package in the lock file was
checked for a ready-made build per system. The base install (cloud mode) has
one for all 24 packages on macOS and all 19 on Windows. The local install
resolves on Windows and on Apple Silicon with macOS 14; on Intel Macs `torch`
has no build, so the setup offers cloud mode only there.

`meeting-summarizer devices` lists audio device names. Without a device for the
computer's sound, recording refuses to start and says what to set.
`system = "none"` records the microphone only, on purpose.

macOS asks for Microphone and Input Monitoring permission for whatever runs the
daemon. On Linux with Wayland, bind `meeting-summarizer toggle` to a system
shortcut if the built-in hotkey does not fire.

## Use

- Press `Ctrl+Alt+R`: recording starts. A red dot shows in a screen corner (configurable).
- Take screenshots as usual.
- Press `Ctrl+Alt+R` again: the meeting is processed and filed.

## CLI

```
meeting-summarizer init         # first-time setup
meeting-summarizer recommend    # which models fit this machine
meeting-summarizer doctor       # check requirements for the current settings
meeting-summarizer devices      # list audio devices
meeting-summarizer autostart install|remove|show
meeting-summarizer daemon       # run the hotkey daemon (foreground)
meeting-summarizer status       # is the daemon running, is a recording active
meeting-summarizer toggle       # start/stop recording without the hotkey
meeting-summarizer pause        # pause/resume
meeting-summarizer stop-daemon  # stop the daemon (finishes a running recording first)
meeting-summarizer process FILE # turn an existing audio file into a meeting folder
meeting-summarizer voices ...   # name the voices it found (local mode)
meeting-summarizer glossary ... # fix words the recognizer keeps getting wrong
meeting-summarizer redact DIR   # manually run / review transcript redaction
meeting-summarizer notes DIR    # write summary/tasks/topics from one overview call
meeting-summarizer enrich DIR   # optional semantic chunk memory-search enrichment
meeting-summarizer conclusions DIR # optional detailed conclusions pass
meeting-summarizer config       # where settings come from, which model serves each task
meeting-summarizer clients ...  # client rules: init, show, pending, accept, reject
```

### Hosted speech-to-text

`[transcription] backend = "openai"` posts to `/audio/transcriptions` and needs a
model that returns timestamps with `response_format=verbose_json` (default
`whisper-1`, which OpenAI retires on 2027-02-26). Any server with the same API
works through `service_url` and `service_key_env`. `backend = "elevenlabs"` uses
Scribe. The recording is converted to 32 kbit/s mono MP3 before upload (about
14 MB per hour). A failed request stops processing with the service's error and
keeps the audio; nothing switches to another service by itself.

## Configuration

Run `meeting-summarizer config` to see the config file path, the client rules path
and which model serves each task.

Settings live in one optional file, `config.toml` (on Linux
`~/.config/meeting_summarizer/config.toml`). Start from
[`meeting_summarizer/examples/config.example.toml`](meeting_summarizer/examples/config.example.toml).
Every key is optional. An environment variable, or a line in the repo `.env`, wins
over the file. A misspelled section or key stops the program with a message that
names it.

### Which LLM does the work

Naming, client detection, screenshot reading, translation, redaction and the
summary each call an LLM. The default is a local Ollama. Any service that speaks
the OpenAI chat API works as well:

```toml
[llm]
provider = "openrouter"            # built in: "ollama", "openai", "openrouter"
model = "<model id>"               # default model for every task

[llm.providers.lmstudio]           # or define your own endpoint
type = "openai"
base_url = "http://127.0.0.1:1234/v1"

[llm.tasks.summary]                # send one task somewhere else
provider = "lmstudio"
model = "<model id>"
```

API keys are read from the environment (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`, or
the variable named by `api_key_env`). Tasks: `naming`, `clients`, `ocr`,
`translate`, `correct`, `redact`, `sweep`, `review`, `summary`, `enrich`,
`conclusions`. A failed call is an error; it is never retried on another provider.

Speech recognition and speaker labelling run locally (faster-whisper, Nemotron).

### Client rules

Meetings are filed into one folder per client. Who your clients are, and how to
recognize them, is in a Markdown file you own (`clients.md` next to `config.toml`):

```bash
meeting-summarizer clients init      # write a starter file
meeting-summarizer clients show
```

Each `## client` section has free text that is shown to the LLM, and optional
lists (`Domains`, `Strong terms`, `Medium terms`, `Aliases`, `Speakers`,
`Decisive names`) that are matched in code before the LLM is asked. A `# Guidance`
section holds free-text rules for telling similar clients apart. The format is
described at the top of `meeting_summarizer/clients.py`. Without the file, the LLM
names the client from each meeting alone.

With `[clients] learn = true`, the LLM is asked after every meeting which new
people, terms and domains identify that client. Its answers are checked against
the meeting text and queued; the rules file changes only when you accept one:

```bash
meeting-summarizer clients pending
meeting-summarizer clients accept 3 7 --as strong
meeting-summarizer clients reject 4      # not proposed again
```

### Recording indicator

`[indicator] modes` chooses how you see that a recording is running: `screen` (a
red dot in a screen corner, the default), `led` (keyboard LED, Linux), `openrgb`
(case lighting), `command` (your own command; `{state}` becomes `recording`,
`paused` or `off`), or `none`. They can be combined.

## Env knobs

| var | default | what |
|---|---|---|
| `MS_HOTKEY` | `<ctrl>+<alt>+r` | pynput hotkey spec |
| `MS_MODE` | `local` | `local` or `cloud` |
| `MS_STORAGE_ROOT` | `~/Meetings` | where finalized folders go |
| `MS_WHISPER_MODEL` | `large-v3` | faster-whisper model (`medium` to save disk) |
| `MS_WHISPER_DEVICE` | `cuda` | `cpu` to fall back |
| `MS_WHISPER_COMPUTE` | `float16` | `int8_float16` to save VRAM |
| `MS_DIARIZE` | `1` | `0` to skip diarization |
| `MS_ASR_BACKEND` | `whisper` | `whisper`, `openai` or `elevenlabs` |
| `MS_DIARIZE_BACKEND` | `nemotron` on Linux, `ecapa` elsewhere | `nemotron`, `ecapa` or `channel` |
| `MS_NEMOTRON_MODEL` | `nvidia/Nemotron-3-Diarization` | model ID or local `.nemo` checkpoint path |
| `MS_NUM_SPEAKERS` | `auto` | Nemotron requires `auto`; fixed counts apply to ECAPA |
| `MS_DIARIZE_DEVICE` | `cuda` | `cpu` to fall back |
| `MS_NAMING_MODEL` | `qwen3:8b` | Ollama model for title |
| `MS_TRANSLATE_MODEL` | inherits `MS_NAMING_MODEL` | Ollama model for hr/bs/sr → en. Recommended: `eurollm:9b-instruct` (~5.6GB, explicit hr/bs/sr training, beats qwen3:8b on gender + idioms). Bigger options: `qwen3:30b-a3b-instruct-2507-q4_K_M`, `gemma3:27b` |
| `MS_SUMMARY_MODEL` | inherits `MS_NAMING_MODEL` | Ollama model for long-context summary. `gemma3:27b` (SWA → small KV cache) or `qwen3:30b-a3b-instruct-2507-q4_K_M` w/ `OLLAMA_KV_CACHE_TYPE=q8_0` |
| `MS_TASK_OWNER` | `You` | person whose own topic-grouped task list is written to `meeting_tasks.md`; use the name your voice is registered under |
| `MS_AUTO_NOTES` | `1` | create `meeting_summary.md`, `meeting_tasks.md`, `meeting_topics.md`, and `meeting_overview.md` with one overview call after redaction |
| `MS_AUTO_ENRICH` | `0` | optional expensive chunk rewrite for `transcript.enriched.md` / `memory_sentences.jsonl` |
| `MS_ENRICH_MODEL` | `qwen3:8b` | Ollama model for pronoun/subject enrichment |
| `MS_CONCLUSIONS_ENABLED` | `0` | optional second notetaker call for `discussion_conclusions.md` |
| `MS_CONCLUSIONS_MODEL` | inherits `MS_SUMMARY_MODEL` | Ollama model for deep topic conclusions. Recommended thinking models: `gpt-oss:20b`, `qwen3:14b`, `qwen3:30b-a3b-instruct-2507-q4_K_M` |
| `MS_CONCLUSIONS_THINK` | `1` | send `think=true` for the topic-conclusion pass |
| `MS_ENRICH_EMBED_BACKEND` | `sentence-transformers` | chunk embeddings backend (`sentence-transformers`, `ollama`, `hash`) |
| `MS_ENRICH_EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | embedding model for semantic chunking |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama URL |

## Storage paths

Per-OS standard folders (Linux shown; `meeting-summarizer config` prints the real ones):

- Settings and client rules: `~/.config/meeting_summarizer/`
- Voices and glossary: `~/.local/share/meeting_summarizer/`
- Active recording: `~/.cache/meeting_summarizer/active/`
- Daemon state: `~/.local/state/meeting_summarizer/` (PID, session.json, daemon.log)
- Final meetings: `[storage] root`, default `~/Meetings/`

## Redacted Notes

After `transcript.redacted.md` is written, the default final step makes one
overview LLM call and splits it into the normal notetaker artifacts.

Output:

- `meeting_summary.md` — TL;DR and decisions.
- `meeting_tasks.md` — short topic-grouped owner tasks, other action items, and blockers.
- `meeting_topics.md` — chronological topics and key entities.
- `meeting_overview.md` — combined source artifact used to split summary/tasks/topics.
- `notes_report.json` — source transcript, model, and artifact paths.

Optional expensive outputs:

- `discussion_conclusions.md` — enable with `MS_CONCLUSIONS_ENABLED=1`.
- `memory_sentences.jsonl`, `transcript.enriched.md`, `enrichment_report.json` — enable with `MS_AUTO_ENRICH=1` or run `meeting-summarizer enrich DIR`.
