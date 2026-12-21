# meeting_summarizer

`meeting_summarizer` is a **hotkey meeting recorder that files its own notes**. Press a
key when a meeting starts and again when it ends. It records your microphone and the
computer's sound, writes a transcript with speaker names, reads the screenshots you took,
gives the meeting a title, works out which client it was with, and puts everything in a
folder for that client.

It is **a hidden background program with no window**. It runs with models on your own
machine (nothing leaves it) or with hosted services (small install, needs an API key).
One setup script looks at your hardware and picks models that fit.

```
Meetings/
  acme/
    quarterly-invoice-review_en_2026-03-04__acme/
      recording.flac
      transcript.md
      meeting_summary.md
      meeting_tasks.md
      screenshot-2026-03-04_10-12-41.png
      meta.json
```

```markdown
### Dana
- [00:00:12] Let's start with the open invoices from last quarter.

### You
- [00:00:19] Three are still unpaid. I sent reminders on Monday.
```

---

## Install

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and `ffmpeg`. uv
fetches the right Python (3.12) by itself. Reading text from screenshots also needs
`tesseract`; without it screenshots are still saved, only their text is skipped.

| System | Before you start |
|---|---|
| Linux | `sudo apt install ffmpeg pulseaudio-utils build-essential` |
| macOS | `brew install ffmpeg` |
| Windows | `winget install Gyan.FFmpeg` |

Then:

```bash
git clone https://github.com/BakirBukvic/meeting_summarizer
cd meeting_summarizer
./scripts/install.sh            # Linux, macOS
.\scripts\install.ps1           # Windows (PowerShell)
```

The script:

1. checks that `uv` and `ffmpeg` are there,
2. installs a small base environment into this folder's `.venv`,
3. looks at your GPU memory, RAM and free disk and recommends **local** or **cloud**
   with models that fit,
4. asks where your meetings should go and writes your settings file,
5. for local mode, asks before downloading the model packages (about 8.5 GB),
6. runs a self-check and tells you what is still missing.

It never uses `sudo`, never installs system packages, writes only to this folder and your
user settings folder, and stops if less than 15 GB of disk is free.

Pass the mode to skip the question: `./scripts/install.sh cloud` or `./scripts/install.sh local`.

**Local mode** also needs [Ollama](https://ollama.com); the script prints the exact
`ollama pull` commands for the models it chose. **Cloud mode** needs `OPENAI_API_KEY` in
your environment (and `ELEVENLABS_API_KEY` if you picked ElevenLabs for speech).

---

## Quick start

The commands below assume the environment is active (`source .venv/bin/activate`, or
`.venv\Scripts\activate` on Windows). Without that, put `uv run` in front.

Check that everything is in place:

```bash
meeting-summarizer doctor
```

Start it:

```bash
meeting-summarizer daemon               # runs until you stop it
meeting-summarizer autostart install    # or: start it at every login
```

Record a meeting:

- Press `Ctrl+Alt+R`. Recording starts and a red dot shows in a screen corner.
- Take screenshots as you normally do. They are added to the meeting.
- Press `Ctrl+Alt+P` to pause and resume.
- Press `Ctrl+Alt+R` again. The meeting is processed and filed.

Turn an audio file you already have into a meeting folder:

```bash
meeting-summarizer process recording.mp3
```

Tell it who your clients are, so meetings land in the right folder:

```bash
meeting-summarizer clients show         # the starter file `init` wrote
```

---

## Local or cloud

| | `mode = "local"` | `mode = "cloud"` |
|---|---|---|
| Speech to text | Whisper on this machine | an OpenAI-style service, or ElevenLabs |
| Speakers | recognized by voice and remembered across meetings | microphone = "You", computer sound = "Others" |
| Titles, clients, translation, notes | Ollama on this machine | OpenAI, OpenRouter, or any OpenAI-style server |
| Privacy | nothing leaves the machine | meeting audio and text go to the service you chose |
| Needs | a capable machine, several GB of downloads | an API key |

The two can be mixed. Every part (speech, speakers, each LLM task) is set separately in
the settings file, so local speech with a hosted LLM works, and so does the reverse.

### Which models fit your machine

`meeting-summarizer recommend` prints this for your hardware. `init` writes it into your
settings.

| NVIDIA GPU memory | Speech-to-text | Speakers | LLM | LLM for summaries |
|---|---|---|---|---|
| 22 GB or more | `large-v3`, float16 | nemotron | `qwen3:8b` | `qwen3:30b` |
| 12 to 21 GB | `large-v3`, float16 | nemotron | `qwen3:8b` | `qwen3:14b` |
| 8 to 11 GB | `large-v3`, float16 | nemotron | `qwen3:8b` | same |
| 6 to 7 GB | `large-v3`, float16 | ecapa | `qwen3:4b` | same |
| 4 to 5 GB | `large-v3`, int8 | ecapa | `qwen3:1.7b` | same |
| under 4 GB, or no GPU | cloud mode | | | |

How the table is calculated:

- **Speech.** `large-v3` peaks at 4.3 GB of GPU memory in float16 and 2.5 GB in int8
  (measured on an RTX 3090).
- **LLM.** A model counts as fitting when its download size plus 2 GB is within the GPU
  memory. Sizes: `qwen3:1.7b` 1.4 GB, `qwen3:4b` 2.5 GB, `qwen3:8b` 5.2 GB, `qwen3:14b`
  9.3 GB, `qwen3:30b` 19 GB.
- **The two never load together.** The LLM is unloaded before speech-to-text starts, so
  the larger of the two decides, not their sum.
- **Apple Silicon.** The LLM runs on the GPU through Ollama, sized to about 60 % of the
  machine's memory. Speech-to-text has no Apple GPU support and runs on the CPU with the
  `small` model; a hosted speech service gives better transcripts there.
- **Nemotron** speaker recognition is used on Linux; other systems get `ecapa`.

Only the 22 GB row has been run on real hardware. The rest follow from the measurements
above. Any model name can be set by hand; the table is a starting point.

### Per operating system

| | Linux | macOS | Windows |
|---|---|---|---|
| Status | used daily | dependency-checked, **not yet run on a Mac** | dependency-checked, **not yet run on Windows** |
| Cloud mode | yes | yes, Apple Silicon and Intel | yes |
| Local mode | yes | Apple Silicon with macOS 14 or newer; not on Intel Macs | yes |
| Local speech-to-text on GPU | NVIDIA | no, CPU | NVIDIA |
| Microphone + computer sound | found automatically | name both devices; computer sound needs a loopback audio device | name both devices; computer sound needs "Stereo Mix" or a virtual audio cable |
| Start at login | systemd user service | launchd agent | Startup folder |

On macOS and Windows, list the device names and put them in the settings file:

```bash
meeting-summarizer devices
```

```toml
[audio]
mic = "MacBook Pro Microphone"
system = "BlackHole 2ch"          # "none" records the microphone only
```

Without a device for the computer's sound, recording refuses to start and says what to
set. A meeting recorded without the other side never happens by accident.

macOS asks for Microphone and Input Monitoring permission for whatever runs the program.
On Linux with Wayland, bind `meeting-summarizer toggle` to a system shortcut if the
built-in hotkey does not fire.

---

## Commands

### Setup

| Command | What it does |
|---|---|
| `init` | First-time setup: recommends a mode and models, asks where meetings go, writes the settings file and a starter client file. |
| `recommend` | Shows which models fit this machine's GPU memory, RAM and disk. |
| `doctor` | Checks everything the current settings need: ffmpeg, audio devices, hotkeys, models, API keys. |
| `devices` | Lists audio devices for `[audio] mic` and `system`. |
| `config` | Shows where settings come from and which model serves each task. |
| `autostart install\|remove\|show` | Starts the program at login. |

`init` flags:

| Flag | Default | Description |
|---|---|---|
| `--mode local\|cloud` | asks, with a recommendation | Where the models run. |
| `--meetings PATH` | asks, `~/Meetings` | Folder where finished meetings are filed. |
| `--llm-model NAME` | recommended model | LLM model name at the chosen provider. Required for cloud mode when not run in a terminal. |
| `--speech openai\|elevenlabs` | `openai` | Cloud mode: the speech-to-text service. |
| `--remind-after MINUTES` | asks, `0` | Remind you on screen after this many recorded minutes. `0` means never. |
| `--force` | off | Replace an existing settings file. The old one is kept as `config.toml.bak`. |

### Recording

| Command | What it does |
|---|---|
| `daemon` | Runs the hotkey recorder in the foreground. |
| `status` | Is it running, and is a recording active. |
| `toggle` | Start or stop recording without the hotkey. |
| `pause` | Pause or resume. |
| `remind` | Send the still-recording reminder once, to try your `[reminder]` settings. |
| `details` | While recording: open the window to set the meeting's clients, people and note. |
| `stop-daemon` | Stop the program. A running recording is finished and filed first. |
| `process FILE` | Turn an existing audio file into a meeting folder. |

`process` flags:

| Flag | Default | Description |
|---|---|---|
| `--screenshot PATH` | none | A screenshot to attach. Repeatable. |
| `--started-at TIME` | the file's modified time | When the meeting started, in ISO 8601. |
| `--client NAME` | none | The client the meeting belongs to. Skips client detection. Repeatable; the first is the folder. |
| `--person NAME` | none | A person in the meeting. Repeatable. |
| `--note TEXT` | none | A note about the meeting for the LLM that writes the title and notes. |
| `--details FILE` | none | A details file written by the meeting details window. |

### Voices (local mode)

The first time someone speaks they appear as `voice_1`, `voice_2` and so on. Name them
once and every past and future meeting uses the name.

| Command | What it does |
|---|---|
| `voices web` | Opens a local web page to listen to each unknown voice and name it. The easiest way. |
| `voices pending` | Lists unknown voices across all meetings. |
| `voices name voice_4 "Sarah"` | Names one. Past meetings are relabelled; `--no-relabel` skips that. |
| `voices review` | Names every unknown voice, one by one, in the terminal. |
| `voices add NAME CLIP` | Registers a voice from a short audio clip (5 to 15 seconds). |
| `voices list` / `voices remove NAME` | Shows or removes known voices. |
| `voices label DIR` | Walks one meeting's voice clips and registers names. |
| `voices rescan` | Re-registers still-unnamed voices from all meetings. |
| `voices reset` / `voices recategorize` | Clears the voice library (with a backup) and optionally rebuilds it from all meetings. |

### Clients and wording

| Command | What it does |
|---|---|
| `clients show` | Lists the clients in your rules file. |
| `clients init` | Writes a starter rules file. |
| `clients pending` | Lists clues the LLM suggests adding. |
| `clients accept ID... [--as LIST]` | Adds suggested clues. `LIST` is `strong`, `medium`, `domain`, `alias`, `speaker` or `decisive`. |
| `clients reject ID...` | Discards suggestions. They are not proposed again. |
| `glossary add WRONG RIGHT` | Fixes a word the recognizer keeps getting wrong. Also `glossary list`, `glossary remove`. |

### Notes on an existing meeting

| Command | What it does |
|---|---|
| `redact DIR` | Writes `transcript.redacted.md` without small talk. `--review` walks the flagged lines; `--names A,B` scrutinizes those names. |
| `notes DIR` | Writes the summary, tasks and topics files. |
| `conclusions DIR` | Writes a longer `discussion_conclusions.md`. |
| `enrich DIR` | Rewrites the transcript so each line stands alone, for search. Slow. |

---

## Configuration

Settings live in one file, `config.toml`. `meeting-summarizer config` prints its path
(on Linux `~/.config/meeting_summarizer/config.toml`). Every key is optional. The full
list with comments is in
[`meeting_summarizer/examples/config.example.toml`](meeting_summarizer/examples/config.example.toml).

```toml
mode = "local"                          # or "cloud"

[storage]
root = "~/Meetings"                     # where finished meetings are filed

[hotkeys]
toggle = "<ctrl>+<alt>+r"
pause = "<ctrl>+<alt>+p"

[indicator]
modes = ["screen"]                      # screen, led, openrgb, command, none

[reminder]
after_minutes = 60                      # 0 = no reminder
repeat_minutes = 15                     # 0 = once
types = ["screen", "sound"]             # screen, sound, openrgb, led, command

[transcription]
model = "large-v3"
language = "auto"                       # or "en", "de", ...
output_language = "en"                  # "auto" keeps the spoken language
hint = ""                               # names and jargon the recognizer should expect

[llm]
provider = "ollama"                     # "ollama", "openai", "openrouter" or your own
model = "qwen3:8b"                      # default model for every task

[models]
summary = "qwen3:14b"                   # a different model for one task

[features]                              # what runs after every meeting
translate = true
redact = true
notes = true

[notes]
owner = "You"                           # whose tasks are listed first
```

A misspelled section or key stops the program with a message that names it. A setting
never silently does nothing. After a change, restart the program.

| Section | What it controls |
|---|---|
| `mode` | `local` or `cloud`. Cloud sets hosted speech, channel speakers and a hosted LLM unless you set those yourself. |
| `[storage]` | The meetings folder. |
| `[hotkeys]` | Start/stop and pause keys, and how long a second press is ignored. |
| `[audio]` | Recording format, device names on macOS and Windows, minimum recording length. |
| `[transcription]` | Local model, device and language, or the hosted service (`backend`, `service_url`, `service_key_env`, `service_model`). |
| `[speakers]` | Backend (`nemotron`, `ecapa`, `channel`), device, and how close a voice must be to a known one. |
| `[llm]` | Default provider and model; `[llm.providers.*]` and `[llm.tasks.*]` add your own endpoints and route single tasks. |
| `[models]` | A model per task on the default provider: `translate`, `summary`, `enrich`, `conclusions`, `review`, `sweep`, `ocr`. |
| `[features]` | Which steps run after a meeting: `translate`, `correct`, `redact`, `review`, `notes`, `enrich`, `conclusions`. |
| `[notes]` | The task owner. |
| `[clients]` | Path of the client rules file, and whether the LLM may suggest new clues. |
| `[screenshots]` | Folders watched for screenshots while recording. |
| `[indicator]` | How you see that a recording is running. |
| `[reminder]` | A reminder that a recording is still running, after a number of recorded minutes. |
| `[details]` | The icon next to the clock that opens the meeting details window. |
| `[env]` | Advanced `MS_*` settings that have no named key. |

An environment variable (`MS_*`) or a line in a `.env` file in the repository folder wins
over the file. Keep API keys in the environment, not in the settings file.

### Which LLM does the work

Titles, client detection, screenshot reading, translation, redaction and the summary
each call an LLM. Any service that speaks the Ollama API or the OpenAI chat API works:

```toml
[llm]
provider = "openrouter"            # built in: "ollama", "openai", "openrouter"
model = "<model id>"

[llm.providers.lmstudio]           # or define your own endpoint
type = "openai"
base_url = "http://127.0.0.1:1234/v1"

[llm.tasks.summary]                # send one task somewhere else
provider = "lmstudio"
model = "<model id>"
```

Keys are read from the environment: `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, or the
variable named by `api_key_env`. The tasks are `naming`, `clients`, `ocr`, `translate`,
`correct`, `redact`, `sweep`, `review`, `summary`, `enrich` and `conclusions`. A failed
call is an error. It is never retried on another provider.

### Hosted speech-to-text

```toml
[transcription]
backend = "openai"                 # or "elevenlabs"
# service_model = "whisper-1"
# service_url = "https://api.groq.com/openai/v1"     # any server with OpenAI's /audio/transcriptions
# service_key_env = "GROQ_API_KEY"
```

`openai` needs a model that returns timestamps with `response_format=verbose_json`. The
default is `whisper-1`, which OpenAI retires on 2027-02-26. `elevenlabs` uses Scribe.
The recording is converted to 32 kbit/s mono MP3 before upload, about 14 MB per hour. A
failed request stops processing with the service's error and keeps the audio.

### Recording indicator

| Mode | What you see |
|---|---|
| `screen` | A red dot in a screen corner. The default. |
| `led` | A keyboard LED. Linux only. |
| `openrgb` | Case or motherboard lighting through OpenRGB. |
| `command` | Your own command. `{state}` becomes `recording`, `paused` or `off`. |
| `none` | Nothing. |

Modes can be combined: `modes = ["screen", "command"]`.

### Meeting details while recording

You know who a meeting is with before it starts, so you can say it instead of letting
the LLM guess. While a recording runs, open the meeting details window and tick the
clients and the people, and write a note.

```toml
[details]
icon = true               # an icon next to the clock while recording
```

| How you open the window | Works on |
|---|---|
| The icon next to the clock, shown only while recording | Linux (AppIndicator), macOS (menu bar), Windows (system tray) |
| `meeting-summarizer details`, which you can bind to a system shortcut | Linux, macOS, Windows |

What your choices do:

| Choice | Effect |
|---|---|
| Clients | The meeting is filed under the first client you tick, and client detection is skipped. The others are kept in `details.md`. |
| People | They are written to `attendees.md` and given to the LLM that writes the title and the notes. |
| Note | Given to the same LLM, and kept in `details.md`. |

The clients and their people come from the client rules file: add a `People:` line under
a client. People of the ticked clients are listed first, and you can add a name that is
not in the file. You can reopen the window and change your choices until the recording
stops. A meeting you leave untouched is processed as before. Ticking a person does not
teach the program that person's voice; that stays with the `voices` commands.

On Linux the icon needs GTK 3 and AppIndicator for the system Python
(`sudo apt install python3-gi gir1.2-ayatanaappindicator3-0.1`), and on GNOME the
AppIndicator extension, which Ubuntu ships enabled. With `icon = true` on a machine
that cannot show it, the program stops at start with the reason.

### Still-recording reminder

A long meeting ends and the recording keeps running. The reminder tells you after a
number of recorded minutes. It is off until you set `after_minutes`.

```toml
[reminder]
after_minutes = 60        # first reminder after an hour of recording
repeat_minutes = 15       # then every 15 minutes; 0 = once
types = ["screen", "sound", "openrgb"]
title = "Still recording"                 # what the on-screen reminder says
message = "{minutes} min recorded."       # {minutes} becomes the recorded minutes
# sound = "~/sounds/chime.wav"
# color = "00FF00"
# flash_seconds = 4
# command = "my-buzzer {minutes}"
```

| Type | What happens | Works on |
|---|---|---|
| `screen` | A desktop notification that shows your `title` and `message`. The default. | Linux, macOS, Windows |
| `sound` | A short sound: a stock sound of your system, or the file in `sound`. | Linux, macOS, Windows (`.wav` only) |
| `openrgb` | Case or motherboard lighting shows `color` for `flash_seconds`, then returns to what it showed. | Wherever OpenRGB runs |
| `led` | The keyboard LED blinks. | Linux |
| `command` | Your own command. `{minutes}` becomes the recorded minutes. | Linux, macOS, Windows |

Where the `screen` reminder appears:

| System | Where | What it needs |
|---|---|---|
| Linux | The desktop's notification area, sent with `notify-send`. | Package `libnotify-bin`. |
| macOS | Notification Center, top right, sent with `osascript`. | Notifications allowed for Script Editor in System Settings. A Focus mode hides it. |
| Windows | A toast above the system tray, sent with PowerShell. | Title up to 63 and message up to 255 characters. Do Not Disturb hides it. |

Minutes count recorded time, so a pause does not move you closer to a reminder. A `sound`
reminder is also captured in the recording, because the program records what your
computer plays. A type that cannot work on your machine stops the program at start with
the reason. `meeting-summarizer remind` sends the reminder once so you can see and hear
your settings.

---

## Client rules

Meetings are filed into one folder per client. Who your clients are, and how to
recognize them, is in a Markdown file you own: `clients.md`, next to `config.toml`.

```markdown
# Clients

## acme
Acme Logistics. Fleet tracking dashboards and monthly invoicing.
- Domains: acme.com
- Strong terms: fleet tracker, route planner
- Speakers: Dana, Alex
- People: Dana, Alex, Sam

# Guidance
Acme and Globex both talk about invoices. Acme meetings mention routes or drivers.
```

Each `## client` section has free text that is shown to the LLM, and optional lists that
are matched in code before the LLM is asked:

| List | Meaning |
|---|---|
| `Domains` | Email or web domains seen in screenshots or said aloud. |
| `Strong terms` | Words that settle the client on their own. |
| `Medium terms` | Words that count as a hint. |
| `Aliases` | Other names for the client. |
| `Speakers` | People whose voice in the meeting points to this client. |
| `Decisive names` | People whose presence settles the client outright. |
| `People` | Who you meet at this client. Offered in the meeting details window; not matched in the transcript. |

`# Guidance` holds free-text rules for telling similar clients apart. Without the file,
the LLM names the client from each meeting alone.

**Letting it learn.** With `[clients] learn = true`, the LLM is asked after every meeting
which new people, terms and domains identify that client. Its answers are checked against
the meeting text and queued. The rules file changes only when you accept one:

```bash
meeting-summarizer clients pending
meeting-summarizer clients accept 3 7 --as strong
meeting-summarizer clients reject 4
```

---

## What a meeting folder contains

| File | Written | Content |
|---|---|---|
| `recording.flac` | always | The stereo recording: microphone left, computer sound right. |
| `transcript.md` | always | The transcript with speaker names and timestamps, in English by default. |
| `transcript.<lang>.md` | non-English meetings | The transcript in the language that was spoken. Bosnian, Croatian and Serbian share one file, `bosnian_transcription.md`. |
| `screenshot-*.png` | when taken | Screenshots from the recording window. Their text is added to the transcript. |
| `attendees.md` | always | The people you ticked in the meeting details window, or an empty list to fill in by hand. |
| `details.md` | when you set meeting details | The clients, people and note you gave while recording. |
| `unknown_voices.md` | when new voices appear | Which voices still need a name, and the commands to name them. |
| `meta.json` | always | Title, client, languages, duration, models used. |
| `transcript.redacted.md` | `redact` on | The transcript without small talk. |
| `meeting_summary.md` | `notes` on | Short summary and decisions. |
| `meeting_tasks.md` | `notes` on | Tasks grouped by topic, the owner's first. |
| `meeting_topics.md` | `notes` on | Topics in order, and the names that came up. |
| `discussion_conclusions.md` | `conclusions` on | Longer conclusions per topic. |

Folders are named `<title>_<lang>_<date>__<client>`. A meeting that mixes two languages
you listed in `[transcription] mix_languages` is tagged like `_de-en_`.

---

## Troubleshooting

Start with `meeting-summarizer doctor`. It names the problem and the fix.

| Symptom | Cause and fix |
|---|---|
| The hotkey does nothing | Check `meeting-summarizer status`. On Wayland, bind `meeting-summarizer toggle` to a system shortcut. On macOS, grant Input Monitoring. |
| "cannot start" on macOS or Windows | No device is set for the computer's sound. Run `meeting-summarizer devices` and fill in `[audio]`. |
| A meeting was not saved | The audio is kept. The log names the file; run `meeting-summarizer process FILE` after fixing the cause. |
| `Ollama model ... not pulled` | Run the `ollama pull` command `doctor` prints. |
| Out of GPU memory | Run `meeting-summarizer recommend` and use the smaller models it lists, or set `compute = "int8_float16"` under `[transcription]`. |
| Everyone is `voice_1`, `voice_2` | Name them once with `meeting-summarizer voices web`. |
| Meetings land in `_unfound` | The client was not recognized. Describe your clients in `clients.md`. |
| A setting has no effect | An environment variable or a `.env` line of the same setting wins. `meeting-summarizer config` shows what is in effect. |

The log is `daemon.log` in the state folder that `meeting-summarizer config` prints.

---

## How it works

1. **Recording.** `ffmpeg` records two inputs into one stereo FLAC file: your microphone
   on the left, the computer's sound on the right. Long recordings are written in
   10-minute segments, so a crash loses at most the current one.
2. **Speech to text.** Locally, faster-whisper transcribes the file. For a non-English
   meeting it also produces an English version. In cloud mode the audio is uploaded to
   the service you chose.
3. **Speakers.** Locally, a diarization model finds who spoke when, and voice
   fingerprints are compared with the people you have named. In cloud mode the louder
   channel decides: left is "You", right is "Others".
4. **Screenshots.** Text is read from each screenshot and placed in the transcript at
   the moment it was taken. `tesseract` does the reading by default. With `[models] ocr`
   set, a vision model does it, and `tesseract` takes over if that call fails (the log
   says so).
5. **Title and client.** The LLM names the meeting. Your client rules are matched in
   code first; the LLM is asked only when they do not settle it.
6. **Notes.** If turned on: small talk is removed, then one LLM call writes the summary,
   tasks and topics.

One meeting is processed at a time, even across several running copies. Every LLM call
goes through one module, so a provider is switched in the settings and nowhere else. When
processing fails, the recording is kept, the log names it, and a desktop notification
tells you.

## Running the tests

```bash
uv run python -m unittest discover -s tests
```

## Project layout

```
scripts/
  install.sh           # one-step setup, Linux and macOS
  install.ps1          # one-step setup, Windows
meeting_summarizer/
  cli.py               # the meeting-summarizer command
  config.py            # config.toml, environment, defaults
  setup_tools.py       # init, doctor, autostart
  recommend.py         # models that fit this machine
  daemon.py            # hotkeys, recording session, indicator
  reminder.py          # the still-recording reminder
  details.py           # clients, people and note the user gives for a meeting
  details_window.py    # the window to give them
  tray.py, tray_gtk.py # the icon next to the clock that opens the window
  control.py           # toggle / pause / stop for the running program
  audio.py             # ffmpeg recording per operating system
  screenshots.py       # collects screenshots taken while recording
  pipeline.py          # everything that happens after a recording stops
  proc_lock.py         # one meeting processed at a time
  transcribe.py        # local speech-to-text
  cloud_stt.py         # hosted speech-to-text
  diarize*.py          # who spoke when: nemotron, ecapa, channel
  voices.py            # the voice library
  voices_web.py        # web page for naming voices
  screenshot_ocr.py    # text from screenshots
  attendees.py         # attendee list from screenshots
  naming.py            # meeting title and client detection
  clients.py           # the client rules file
  client_learning.py   # suggested client clues
  llm.py               # the one place every LLM call leaves the program
  translate.py         # LLM translation
  correct.py           # LLM fix-up of recognition errors
  redact.py, sweep.py  # small-talk removal and its second pass
  review.py            # review of the translated transcript
  enrich.py            # summary, tasks, topics, conclusions
  glossary.py          # word substitutions
  notify.py            # desktop notifications
  indicator.py         # the red dot
  examples/            # config.example.toml, clients.example.md
tests/                 # the test suite
```
