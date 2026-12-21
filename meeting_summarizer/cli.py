from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import signal
import sys
from pathlib import Path

from .config import CONFIG
from . import control
from .daemon import daemon_pid, run_daemon
from .enrich import enrich_redacted_transcript, write_discussion_conclusions, write_meeting_notes
from .glossary import Glossary
from .pipeline import finalize
from .redact import redact_transcript, review_decisions
from .voice_admin import rescan_meetings
from .voices import VoiceLibrary


def _cmd_daemon(_args: argparse.Namespace) -> int:
    return run_daemon(CONFIG)


def _cmd_status(_args: argparse.Namespace) -> int:
    pid = daemon_pid(CONFIG)
    if pid:
        print(f"daemon running pid={pid}")
        if CONFIG.session_file.exists():
            print(f"session active: {CONFIG.session_file}")
            print(CONFIG.session_file.read_text(encoding="utf-8"))
        else:
            print("idle")
        return 0
    print("daemon not running")
    return 1


def _send(cmd: str, unix_signal: str, done: str) -> int:
    """Send a command to the daemon over its control channel. A Linux daemon
    started before the control channel existed is reached with the Unix signal."""
    reply = control.send(CONFIG.state_dir, cmd)
    if reply and reply.get("ok"):
        print(f"{done} (pid={reply.get('pid')})")
        return 0
    if reply:
        print(f"daemon refused {cmd}: {reply.get('error')}", file=sys.stderr)
        return 1
    pid = daemon_pid(CONFIG)
    if pid and hasattr(signal, unix_signal):
        os.kill(pid, getattr(signal, unix_signal))
        print(f"{done} (pid={pid}, by signal)")
        return 0
    print("daemon not running; start with `meeting-summarizer daemon`", file=sys.stderr)
    return 1


def _cmd_stop_daemon(_args: argparse.Namespace) -> int:
    return _send("stop", "SIGTERM", "stop sent")


def _cmd_toggle(_args: argparse.Namespace) -> int:
    return _send("toggle", "SIGUSR1", "toggle sent")


def _cmd_remind(_args: argparse.Namespace) -> int:
    from . import reminder

    types, problems = reminder.check(CONFIG)
    if problems:
        print("reminder cannot be sent: " + "; ".join(problems), file=sys.stderr)
        return 1
    reply = control.send(CONFIG.state_dir, "remind")
    if reply and reply.get("ok"):
        print(f"reminder sent through: {', '.join(sorted(types))} (pid={reply.get('pid')})")
        return 0
    if reply:
        print(f"daemon refused remind: {reply.get('error')} (restart the daemon after an update)", file=sys.stderr)
        return 1
    print("daemon not running; start with `meeting-summarizer daemon`", file=sys.stderr)
    return 1


def _cmd_details(_args: argparse.Namespace) -> int:
    from .details_window import run as run_details_window

    return run_details_window()


def _cmd_tray(args: argparse.Namespace) -> int:
    from .tray import run as run_tray

    return run_tray(args.parent_pid)


def _cmd_indicator(_args: argparse.Namespace) -> int:
    from .indicator import run as run_indicator
    return run_indicator()


def _cmd_pause(_args: argparse.Namespace) -> int:
    return _send("pause", "SIGUSR2", "pause/resume sent")


def _cmd_devices(_args: argparse.Namespace) -> int:
    import subprocess

    from .audio import AudioError, list_devices_command

    try:
        cmd = list_devices_command(CONFIG.audio_backend)
    except AudioError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"audio backend: {CONFIG.audio_backend}   ({' '.join(cmd)})")
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    except FileNotFoundError:
        print(f"{cmd[0]} not found on PATH", file=sys.stderr)
        return 1
    # ffmpeg prints device lists on stderr and exits non-zero after listing.
    print((out.stdout + out.stderr).strip())
    print("\nPut the names into config.toml:  [audio]  mic = \"...\"  system = \"...\"")
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    from .setup_tools import run_init

    return run_init(args)


def _cmd_recommend(_args: argparse.Namespace) -> int:
    from .setup_tools import run_recommend

    return run_recommend()


def _cmd_doctor(_args: argparse.Namespace) -> int:
    from .setup_tools import run_doctor

    return run_doctor(CONFIG)


def _cmd_autostart(args: argparse.Namespace) -> int:
    from .setup_tools import run_autostart

    return run_autostart(args)


def _cmd_process(args: argparse.Namespace) -> int:
    audio = Path(args.audio).expanduser().resolve()
    if not audio.exists():
        print(f"file not found: {audio}", file=sys.stderr)
        return 1
    if getattr(args, "started_at", None):
        try:
            started_at = dt.datetime.fromisoformat(args.started_at)
        except ValueError:
            print(f"invalid --started-at (need ISO 8601): {args.started_at}", file=sys.stderr)
            return 1
    else:
        started_at = dt.datetime.fromtimestamp(audio.stat().st_mtime)
    screenshots = [Path(s).expanduser().resolve() for s in (getattr(args, "screenshot", None) or [])]
    from . import details as meeting_details

    try:
        said = meeting_details.MeetingDetails()
        if args.details:
            details_path = Path(args.details).expanduser()
            if not details_path.exists():
                raise meeting_details.DetailsError(f"--details file not found: {details_path}")
            said = meeting_details.load(details_path)
        if args.client or args.person or args.note:
            said = meeting_details.build(
                [*said.clients, *(args.client or [])], [*said.people, *(args.person or [])],
                "\n".join(t for t in (said.note, args.note or "") if t), "process",
            )
    except meeting_details.DetailsError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    target = finalize(audio, screenshots, CONFIG, started_at, said)
    if target is None:
        return 2
    print(f"saved: {target}")
    return 0


def _cmd_voices_add(args: argparse.Namespace) -> int:
    clip = Path(args.clip).expanduser().resolve()
    if not clip.exists():
        print(f"clip not found: {clip}", file=sys.stderr)
        return 1
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    lib = VoiceLibrary(CONFIG)
    voice = lib.add(args.name, clip, notes=args.notes or "")
    print(f"added '{voice.name}' (samples now: {len(voice.samples)})")
    return 0


def _cmd_voices_list(_args: argparse.Namespace) -> int:
    lib = VoiceLibrary(CONFIG)
    if not lib.voices:
        print("(empty)")
        return 0
    for v in lib.voices:
        print(f"- {v.name}  samples={len(v.samples)}  notes={v.notes!r}")
    return 0


def _cmd_voices_remove(args: argparse.Namespace) -> int:
    lib = VoiceLibrary(CONFIG)
    if lib.remove(args.name):
        print(f"removed '{args.name}'")
        return 0
    print(f"no voice named '{args.name}'", file=sys.stderr)
    return 1


def _cmd_voices_pending(args: argparse.Namespace) -> int:
    lib = VoiceLibrary(CONFIG)
    if not lib.pending:
        print("(no pending unknown voices)")
        return 0
    for p in lib.pending:
        meetings = ", ".join(Path(m["path"]).name for m in p.meetings[:3])
        more = "" if len(p.meetings) <= 3 else f" (+{len(p.meetings) - 3} more)"
        print(
            f"- {p.id}  meetings={len(p.meetings)}  samples={len(p.samples)}  "
            f"first={p.first_seen[:10]}  last={p.last_seen[:10]}\n"
            f"     in: {meetings}{more}"
        )
    return 0


def _cmd_voices_name(args: argparse.Namespace) -> int:
    """Promote a pending voice id (e.g. voice_4) to a real name (e.g. 'Sarah')."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    lib = VoiceLibrary(CONFIG)
    pv = next((p for p in lib.pending if p.id == args.id), None)
    if pv is None:
        print(f"no pending voice id={args.id!r}", file=sys.stderr)
        return 1
    meetings = list(pv.meetings)
    voice = lib.promote_pending(args.id, args.name)
    print(f"promoted {args.id} → '{voice.name}' (samples: {len(voice.samples)})")
    if not args.no_relabel:
        # Use the saved meetings list (which we captured before promotion wiped pending).
        touched = 0
        for m in meetings:
            mpath = Path(m["path"])
            if not mpath.exists():
                continue
            transcript = mpath / "transcript.md"
            meta = mpath / "meta.json"
            if transcript.exists():
                text = transcript.read_text(encoding="utf-8")
                replacements = [args.id, m.get("label") or ""]
                changed = False
                for old in replacements:
                    if not old or old == args.name:
                        continue
                    if old in text:
                        text = text.replace(old, args.name)
                        changed = True
                if changed:
                    transcript.write_text(text, encoding="utf-8")
                    touched += 1
            if meta.exists():
                try:
                    md = json.loads(meta.read_text(encoding="utf-8"))
                    for entry in md.get("speakers", []) + md.get("voice_clips", []):
                        if entry.get("label") in (args.id, m.get("label")):
                            entry["label"] = args.name
                    meta.write_text(json.dumps(md, indent=2), encoding="utf-8")
                except json.JSONDecodeError:
                    pass
        print(f"retroactively updated {touched} past meetings")
    return 0


def _cmd_voices_review(_args: argparse.Namespace) -> int:
    """Walk through every pending voice; play clip; ask for name."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    lib = VoiceLibrary(CONFIG)
    if not lib.pending:
        print("(no pending unknown voices)")
        return 0
    print(f"{len(lib.pending)} pending voices. Type a name (blank = skip, 's' = skip, 'q' = quit).")
    for pv in list(lib.pending):
        sample_paths = [CONFIG.voices_dir / s for s in pv.samples if (CONFIG.voices_dir / s).exists()]
        if not sample_paths:
            print(f"\n--- {pv.id} (no samples on disk, skipping) ---")
            continue
        clip = sample_paths[0]
        print(f"\n--- {pv.id} ---")
        print(f"  meetings: {len(pv.meetings)}  samples: {len(pv.samples)}")
        print(f"  play: ffplay -autoexit -nodisp '{clip}'")
        try:
            ans = input("name> ").strip()
        except EOFError:
            break
        if ans.lower() in {"q", "quit", "exit"}:
            break
        if not ans or ans.lower() == "s":
            continue
        meetings = list(pv.meetings)
        voice = lib.promote_pending(pv.id, ans)
        # Retroactive relabel.
        touched = 0
        for m in meetings:
            mpath = Path(m["path"])
            if not mpath.exists():
                continue
            transcript = mpath / "transcript.md"
            meta = mpath / "meta.json"
            if transcript.exists():
                text = transcript.read_text(encoding="utf-8")
                changed = False
                for old in (pv.id, m.get("label") or ""):
                    if old and old != ans and old in text:
                        text = text.replace(old, ans)
                        changed = True
                if changed:
                    transcript.write_text(text, encoding="utf-8")
                    touched += 1
            if meta.exists():
                try:
                    md = json.loads(meta.read_text(encoding="utf-8"))
                    for entry in md.get("speakers", []) + md.get("voice_clips", []):
                        if entry.get("label") in (pv.id, m.get("label")):
                            entry["label"] = ans
                    meta.write_text(json.dumps(md, indent=2), encoding="utf-8")
                except json.JSONDecodeError:
                    pass
        print(f"  registered as '{voice.name}', updated {touched} past meetings")
    return 0


def _cmd_voices_web(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from .voices_web import run as run_web
    return run_web(CONFIG, port=args.port, open_browser=not args.no_browser)


def _print_rescan_report(report) -> None:
    if report.missing_root:
        print(f"no meetings folder: {CONFIG.storage_root}", file=sys.stderr)
        return
    for event in report.events:
        note = ""
        if event.matched_name:
            note = f"  (nearest known {event.matched_name!r} @ {event.matched_score:.2f})"
        clip = f" clip={event.clip}" if event.clip else ""
        print(f"  rescanned {event.meeting}/{event.label} -> pending {event.pending_id}{clip}{note}")
    print(f"clusters scanned: {report.seen}")
    print(f"  re-registered as pending: {report.registered}")
    print(f"  already matched a named voice (skipped): {report.matched_named}")
    print(f"  skipped named labels: {report.skipped_named}")
    print(f"  skipped empty embeddings: {report.skipped_empty}")
    print(f"  skipped duplicate clips: {report.skipped_duplicate}")


def _cmd_voices_rescan(args: argparse.Namespace) -> int:
    """Walk every meeting folder, look at .voice_embeddings.json, and re-register
    clusters whose label is still 'voice_N' as pending voices so they show up in
    the web UI for review.

    Without --force: skips clusters that already match a named voice above the
    similarity threshold (avoids polluting pending with already-recognized voices).

    With --force: re-registers EVERY cluster regardless of match — useful when you
    want to audit auto-matches, or when transcripts still show voice_N because
    they were processed before voices were named.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    report = rescan_meetings(
        CONFIG,
        include_named=bool(args.all or args.force),
        separate=bool(args.separate or args.force),
    )
    _print_rescan_report(report)
    return 1 if report.missing_root else 0


def _cmd_voices_reset(args: argparse.Namespace) -> int:
    if not args.yes:
        print("refusing to reset without --yes", file=sys.stderr)
        return 2
    lib = VoiceLibrary(CONFIG)
    info = lib.reset(backup=not args.no_backup, delete_samples=not args.keep_samples)
    print(
        "reset active voice library: "
        f"known={info['known']} pending={info['pending']} "
        f"samples={info['samples']} pending_samples={info['pending_samples']}"
    )
    if info["backup_dir"]:
        print(f"backup: {info['backup_dir']}")
    return 0


def _cmd_voices_recategorize(args: argparse.Namespace) -> int:
    if not args.yes:
        print("refusing to recategorize without --yes", file=sys.stderr)
        return 2
    lib = VoiceLibrary(CONFIG)
    info = lib.reset(backup=not args.no_backup, delete_samples=not args.keep_samples)
    print(
        "reset active voice library: "
        f"known={info['known']} pending={info['pending']} "
        f"samples={info['samples']} pending_samples={info['pending_samples']}"
    )
    if info["backup_dir"]:
        print(f"backup: {info['backup_dir']}")
    report = rescan_meetings(CONFIG, include_named=True, separate=not bool(args.group_similar))
    _print_rescan_report(report)
    if report.missing_root:
        return 1
    return 0


def _cmd_voices_label(args: argparse.Namespace) -> int:
    """Interactive: walk through a meeting's voice clips and register names."""
    meeting_dir = Path(args.meeting_dir).expanduser().resolve()
    voices_dir = meeting_dir / "voices"
    if not voices_dir.exists():
        print(f"no voices folder in {meeting_dir}", file=sys.stderr)
        return 1
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    lib = VoiceLibrary(CONFIG)
    clips = sorted(p for p in voices_dir.glob("*.wav"))
    if not clips:
        print("no .wav clips found")
        return 0
    print(f"{len(clips)} clips. For each, type a name (or blank to skip).")
    for clip in clips:
        print(f"\n--- {clip.name} ---")
        print(f"  play: ffplay -autoexit -nodisp '{clip}'  (or open in any audio player)")
        try:
            name = input("name> ").strip()
        except EOFError:
            break
        if not name:
            continue
        v = lib.add(name, clip)
        print(f"  registered as '{v.name}'")
    print("\ndone. Future meetings will auto-label these speakers.")
    return 0


def _cmd_redact(args: argparse.Namespace) -> int:
    meeting_dir = Path(args.meeting_dir).expanduser().resolve()
    if not meeting_dir.exists():
        print(f"meeting dir not found: {meeting_dir}", file=sys.stderr)
        return 1
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.review:
        review_decisions(meeting_dir, CONFIG)
        return 0
    names = [n.strip() for n in (args.names or "").split(",") if n.strip()]
    from .redact import DEFAULT_REDACT_CAP
    cap = args.max_redact_ratio if args.max_redact_ratio is not None else DEFAULT_REDACT_CAP
    report = redact_transcript(meeting_dir, CONFIG, names_hint=names, redact_cap=cap)
    notes_msg = ""
    if CONFIG.auto_notes and (meeting_dir / "transcript.redacted.md").exists():
        try:
            notes_report = write_meeting_notes(meeting_dir, CONFIG)
            notes_msg = f" Notes written from {notes_report.bullets_total} bullets."
        except Exception as exc:
            notes_msg = f" Notes failed: {exc}."
    enrich_msg = ""
    if CONFIG.auto_enrich and (meeting_dir / "transcript.redacted.md").exists():
        try:
            enrich_report = enrich_redacted_transcript(meeting_dir, CONFIG)
            enrich_msg = (
                f" Enriched {enrich_report.chunks} chunks"
                f" ({len(enrich_report.failed_chunks)} failed)."
            )
        except Exception as exc:
            enrich_msg = f" Enrich failed: {exc}."
    print(
        f"flagged {report.bullets_redacted}/{report.bullets_total} bullets "
        f"({len(report.failed_chunks)} failed chunks). "
        f"Review with: meeting-summarizer redact {meeting_dir} --review"
        f"{notes_msg}"
        f"{enrich_msg}"
    )
    return 0


def _cmd_notes(args: argparse.Namespace) -> int:
    meeting_dir = Path(args.meeting_dir).expanduser().resolve()
    if not meeting_dir.exists():
        print(f"meeting dir not found: {meeting_dir}", file=sys.stderr)
        return 1
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        report = write_meeting_notes(meeting_dir, CONFIG)
    except FileNotFoundError as exc:
        print(f"transcript not found: {exc}", file=sys.stderr)
        return 1
    print(
        f"wrote notes from {Path(report.source_transcript).name}: "
        f"{report.summary_path}, {report.tasks_path}, {report.topics_path}"
    )
    return 0


def _cmd_enrich(args: argparse.Namespace) -> int:
    meeting_dir = Path(args.meeting_dir).expanduser().resolve()
    if not meeting_dir.exists():
        print(f"meeting dir not found: {meeting_dir}", file=sys.stderr)
        return 1
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        report = enrich_redacted_transcript(meeting_dir, CONFIG)
    except FileNotFoundError as exc:
        print(f"redacted transcript not found: {exc}", file=sys.stderr)
        return 1
    print(
        f"enriched {report.chunks} chunks from {Path(report.source_transcript).name} "
        f"({len(report.failed_chunks)} failed). wrote: {report.output_path}"
    )
    return 0


def _cmd_conclusions(args: argparse.Namespace) -> int:
    meeting_dir = Path(args.meeting_dir).expanduser().resolve()
    if not meeting_dir.exists():
        print(f"meeting dir not found: {meeting_dir}", file=sys.stderr)
        return 1
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        output_path = write_discussion_conclusions(meeting_dir, CONFIG, force=True)
    except FileNotFoundError as exc:
        print(f"transcript not found: {exc}", file=sys.stderr)
        return 1
    print(f"wrote: {output_path}")
    return 0


_ACCEPT_AS = {
    "strong": "strong_terms",
    "medium": "medium_terms",
    "domain": "domains",
    "alias": "aliases",
    "speaker": "speakers",
    "decisive": "decisive_names",
}
# Where an accepted suggestion goes when --as is not given. A person's name is a
# strong term, not a decisive name: decisive names override all other evidence.
_ACCEPT_DEFAULT = {"person": "strong", "term": "medium", "domain": "domain"}


def _cmd_clients_show(_args: argparse.Namespace) -> int:
    from . import clients

    path = CONFIG.clients_file
    print(f"rules file: {path}{'' if path.exists() else '  (does not exist yet)'}")
    rules = clients.load(path)
    for p in rules.profiles:
        n = len(p.domains) + len(p.strong_terms) + len(p.medium_terms) + len(p.speakers) + len(p.decisive_names)
        print(f"  {p.slug:24} {n:3} clues, {len(p.aliases)} aliases")
    pending = [s for s in clients.load_suggestions(path) if s.status == "pending"]
    print(f"{len(rules.profiles)} clients, {len(pending)} pending suggestions")
    return 0


def _cmd_clients_init(_args: argparse.Namespace) -> int:
    from . import clients

    path = CONFIG.clients_file
    if path.exists():
        print(f"already exists: {path}", file=sys.stderr)
        return 1
    example = Path(__file__).resolve().parent / "examples" / "clients.example.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
    clients.load(path)
    print(f"wrote {path} - edit it to describe your clients")
    return 0


def _cmd_clients_pending(_args: argparse.Namespace) -> int:
    from . import clients

    pending = [s for s in clients.load_suggestions(CONFIG.clients_file) if s.status == "pending"]
    if not pending:
        print("no pending suggestions")
        return 0
    for s in pending:
        what = "new client" if s.kind == "client" else f"{s.kind} for {s.slug}"
        print(f"{s.id:4}  {what:28} {s.value!r:32} from {s.meeting}")
    print("\naccept: meeting-summarizer clients accept <id> [--as strong|medium|domain|alias|speaker|decisive]")
    print("reject: meeting-summarizer clients reject <id>")
    return 0


def _cmd_clients_decide(args: argparse.Namespace) -> int:
    from . import clients

    path = CONFIG.clients_file
    items = clients.load_suggestions(path)
    by_id = {s.id: s for s in items}
    missing = [i for i in args.ids if i not in by_id or by_id[i].status != "pending"]
    if missing:
        print(f"not a pending suggestion: {', '.join(map(str, missing))}", file=sys.stderr)
        return 1
    for i in args.ids:
        s = by_id[i]
        if args.decision == "reject":
            s.status = "rejected"
            print(f"rejected {s.value!r} ({s.slug})")
            continue
        if s.kind == "client":
            clients.add_client(path, s.slug)
            print(f"added client {s.slug!r} to {path}")
        else:
            target = getattr(args, "accept_as", None) or _ACCEPT_DEFAULT[s.kind]
            added = clients.add_value(path, s.slug, _ACCEPT_AS[target], s.value)
            print(f"{'added' if added else 'already present:'} {s.value!r} -> {s.slug} ({target})")
        s.status = "accepted"
    clients.save_suggestions(path, items)
    return 0


def _cmd_config(_args: argparse.Namespace) -> int:
    from . import llm
    from .config import config_file
    from .llm_tasks import TASKS

    path = config_file()
    print(f"config file : {path}{'' if path.exists() else '  (not created; defaults and environment apply)'}")
    print(f"client rules: {CONFIG.clients_file}{'' if CONFIG.clients_file.exists() else '  (not created)'}")
    print(f"all settings: {Path(__file__).resolve().parent / 'examples' / 'config.example.toml'}")
    print(f"meetings    : {CONFIG.storage_root}")
    print(f"voices      : {CONFIG.voices_dir}")
    print(f"state, log  : {CONFIG.state_dir}")
    print(f"indicator   : {CONFIG.indicator_mode}")
    if CONFIG.reminder_after_minutes > 0:
        repeat = f", then every {CONFIG.reminder_repeat_minutes:g} min" if CONFIG.reminder_repeat_minutes > 0 else ", once"
        print(f"reminder    : after {CONFIG.reminder_after_minutes:g} recorded min{repeat}; types: {CONFIG.reminder_types}")
    else:
        print("reminder    : off")
    print(f"details icon: {'on' if CONFIG.details_icon else 'off'} (clients, people and note while recording; also `meeting-summarizer details`)")
    print(f"mode        : {CONFIG.mode}")
    if CONFIG.asr_backend == "whisper":
        print(f"speech      : whisper {CONFIG.whisper_model} on {CONFIG.whisper_device} (this machine); speakers: {CONFIG.diarize_backend}")
    else:
        from .cloud_stt import CloudSTTError, settings as stt_settings
        try:
            stt = stt_settings(CONFIG)
            print(f"speech      : {stt['backend']} {stt['model']} at {stt['base_url']}; speakers: {CONFIG.diarize_backend}")
        except CloudSTTError as exc:
            print(f"speech      : ERROR: {exc}")
    print(f"audio       : {CONFIG.audio_backend}  mic={CONFIG.audio_mic or '(default)'}  system={CONFIG.audio_system or '(default)'}")
    defaults = {
        "naming": CONFIG.naming_model, "clients": CONFIG.naming_model, "ocr": CONFIG.ocr_model,
        "translate": CONFIG.translate_model, "correct": CONFIG.naming_model, "redact": CONFIG.naming_model,
        "sweep": CONFIG.sweeper_model or CONFIG.naming_model,
        "review": CONFIG.review_model or CONFIG.translate_model or CONFIG.naming_model,
        "summary": CONFIG.summary_model or CONFIG.enrich_model, "enrich": CONFIG.enrich_model,
        "conclusions": CONFIG.conclusions_model or CONFIG.summary_model or CONFIG.enrich_model,
    }
    print("LLM per task:")
    status = 0
    for task in TASKS:
        if task == "ocr" and not defaults[task] and "ocr" not in CONFIG.llm_tasks:
            print(f"  {task:12} tesseract (no vision model set)")
            continue
        try:
            provider, model = llm.resolve(CONFIG, task, defaults[task])
            print(f"  {task:12} {provider.name:12} {model:40} {provider.base_url}")
        except ValueError as exc:
            print(f"  {task:12} ERROR: {exc}")
            status = 1
    return status


def _cmd_glossary_add(args: argparse.Namespace) -> int:
    g = Glossary.load(CONFIG)
    g.add(args.wrong, args.right)
    print(f"added: {args.wrong!r} → {args.right!r}  (total={len(g.pairs)})")
    return 0


def _cmd_glossary_list(_args: argparse.Namespace) -> int:
    g = Glossary.load(CONFIG)
    if not g.pairs:
        print("(empty)")
        return 0
    for k, v in sorted(g.pairs.items()):
        print(f"  {k!r:30s} → {v!r}")
    print(f"\nfile: {g.path}")
    return 0


def _cmd_glossary_remove(args: argparse.Namespace) -> int:
    g = Glossary.load(CONFIG)
    if g.remove(args.wrong):
        print(f"removed {args.wrong!r}")
        return 0
    print(f"not found: {args.wrong!r}", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("meeting-summarizer")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("daemon", help="run hotkey daemon (foreground)").set_defaults(func=_cmd_daemon)
    sub.add_parser("status", help="daemon + session status").set_defaults(func=_cmd_status)
    sub.add_parser("stop-daemon", help="stop daemon").set_defaults(func=_cmd_stop_daemon)
    sub.add_parser("toggle", help="toggle recording (alternative to hotkey)").set_defaults(func=_cmd_toggle)
    sub.add_parser("pause", help="pause/resume the active recording (alternative to pause hotkey)").set_defaults(func=_cmd_pause)
    sub.add_parser("remind", help="send the still-recording reminder once, to try your [reminder] settings").set_defaults(func=_cmd_remind)
    sub.add_parser("details", help="while recording: open the window to set the meeting's clients, people and note").set_defaults(func=_cmd_details)
    tr = sub.add_parser("tray", help="internal: the meeting details icon on macOS and Windows, started by the daemon")
    tr.add_argument("parent_pid", type=int)
    tr.set_defaults(func=_cmd_tray)
    sub.add_parser("indicator", help="run a tiny always-on-top red dot while a recording is active (run with & to background)").set_defaults(func=_cmd_indicator)

    pp = sub.add_parser("process", help="post-process an existing mp3/wav into a meeting folder")
    pp.add_argument("audio", help="path to audio file")
    pp.add_argument("--screenshot", action="append", default=[], help="path to a screenshot to attach (repeatable)")
    pp.add_argument("--started-at", default=None, help="ISO 8601 timestamp; defaults to audio file mtime")
    pp.add_argument("--client", action="append", default=[], help="client the meeting belongs to; skips client detection (repeatable, the first is the folder)")
    pp.add_argument("--person", action="append", default=[], help="a person in the meeting (repeatable)")
    pp.add_argument("--note", default="", help="a note about the meeting for the LLM that writes the title and notes")
    pp.add_argument("--details", default=None, help="a details file written by the meeting details window")
    pp.set_defaults(func=_cmd_process)

    voices = sub.add_parser("voices", help="manage voice library").add_subparsers(dest="vcmd", required=True)

    va = voices.add_parser("add", help="register a voice from a clip")
    va.add_argument("name", help="display name (e.g. 'Sarah')")
    va.add_argument("clip", help="path to a short .wav (5-15s ideal)")
    va.add_argument("--notes", default="", help="free-form notes")
    va.set_defaults(func=_cmd_voices_add)

    voices.add_parser("list", help="list known voices").set_defaults(func=_cmd_voices_list)

    vr = voices.add_parser("remove", help="remove a voice by name")
    vr.add_argument("name")
    vr.set_defaults(func=_cmd_voices_remove)

    voices.add_parser(
        "pending", help="list cross-meeting unknown voices (voice_1, voice_2, ...)"
    ).set_defaults(func=_cmd_voices_pending)

    vn = voices.add_parser("name", help="promote a pending voice id to a real name")
    vn.add_argument("id", help="pending voice id like 'voice_4'")
    vn.add_argument("name", help="real name (e.g. 'Sarah')")
    vn.add_argument("--no-relabel", action="store_true", help="skip retroactive relabel of past meetings")
    vn.set_defaults(func=_cmd_voices_name)

    voices.add_parser(
        "review", help="interactively name every pending voice"
    ).set_defaults(func=_cmd_voices_review)

    vz = voices.add_parser("reset", help="clear known + pending voices, with backup by default")
    vz.add_argument("--yes", action="store_true", help="required confirmation")
    vz.add_argument("--no-backup", action="store_true", help="delete active voice data instead of moving it to backups/")
    vz.add_argument("--keep-samples", action="store_true", help="keep active samples/ and pending_samples/ folders")
    vz.set_defaults(func=_cmd_voices_reset)

    vc = voices.add_parser(
        "recategorize",
        help="reset the active voice library, then rescan all meeting voice clusters into pending review",
    )
    vc.add_argument("--yes", action="store_true", help="required confirmation")
    vc.add_argument("--no-backup", action="store_true", help="delete active voice data instead of moving it to backups/")
    vc.add_argument("--keep-samples", action="store_true", help="keep active samples/ and pending_samples/ folders")
    vc.add_argument("--group-similar", action="store_true", help="group similar clips into one pending row; default is one row per cluster")
    vc.set_defaults(func=_cmd_voices_recategorize)

    vl = voices.add_parser("label", help="walk a meeting's voice clips and register names")
    vl.add_argument("meeting_dir", help="path to a meeting folder")
    vl.set_defaults(func=_cmd_voices_label)

    vw = voices.add_parser("web", help="launch a local web UI for naming voices (recommended)")
    vw.add_argument("--port", type=int, default=8765, help="port to bind on 127.0.0.1 (default 8765)")
    vw.add_argument("--no-browser", action="store_true", help="do not auto-open the browser")
    vw.set_defaults(func=_cmd_voices_web)

    rs = voices.add_parser(
        "rescan",
        help="walk all meetings and re-register still-unnamed clusters as pending voices",
    )
    rs.add_argument("--all", action="store_true",
                    help="include clusters already labeled with real names; use after bad auto-labels")
    rs.add_argument("--separate", action="store_true",
                    help="create one pending row per cluster instead of grouping by similarity")
    rs.add_argument("--force", action="store_true",
                    help="old audit mode: equivalent to --all --separate")
    rs.set_defaults(func=_cmd_voices_rescan)

    rd = sub.add_parser("redact", help="strip small-talk / jokes / negative-person mentions from transcript")
    rd.add_argument("meeting_dir", help="path to a meeting folder")
    rd.add_argument("--review", action="store_true", help="interactively walk flagged bullets after a prior run")
    rd.add_argument("--names", default="", help="comma-separated names to scrutinize (e.g. 'Joe,Marko')")
    rd.add_argument("--max-redact-ratio", type=float, default=None, help="reject any chunk wanting to cut more than this fraction (default: redact.DEFAULT_REDACT_CAP)")
    rd.set_defaults(func=_cmd_redact)

    nt = sub.add_parser("notes", help="write meeting summary/tasks/topics with one overview LLM call")
    nt.add_argument("meeting_dir", help="path to a meeting folder")
    nt.set_defaults(func=_cmd_notes)

    en = sub.add_parser("enrich", help="semantic-chunk transcript.redacted.md and resolve pronouns/subjects")
    en.add_argument("meeting_dir", help="path to a meeting folder")
    en.set_defaults(func=_cmd_enrich)

    co = sub.add_parser("conclusions", help="write discussion_conclusions.md for a meeting")
    co.add_argument("meeting_dir", help="path to a meeting folder")
    co.set_defaults(func=_cmd_conclusions)

    ini = sub.add_parser("init", help="first-time setup: write config.toml and a starter client rules file")
    ini.add_argument("--mode", choices=("local", "cloud"), help="local = models on this machine; cloud = hosted services")
    ini.add_argument("--meetings", help="folder where finished meetings are filed")
    ini.add_argument("--llm-model", help="LLM model name at the chosen provider")
    ini.add_argument("--speech", choices=("openai", "elevenlabs"), help="cloud mode: speech-to-text service")
    ini.add_argument("--remind-after", type=float, metavar="MINUTES", help="remind you on screen after this many recorded minutes (0 = never)")
    ini.add_argument("--force", action="store_true", help="replace an existing config.toml (the old one is kept as config.toml.bak)")
    ini.set_defaults(func=_cmd_init)
    sub.add_parser("recommend", help="show which models fit this machine's GPU memory, RAM and disk").set_defaults(func=_cmd_recommend)
    sub.add_parser("doctor", help="check that everything this setup needs is installed and reachable").set_defaults(func=_cmd_doctor)
    sub.add_parser("devices", help="list audio devices to use in [audio] mic / system").set_defaults(func=_cmd_devices)
    au = sub.add_parser("autostart", help="start the daemon at login (systemd on Linux, launchd on macOS, Startup folder on Windows)")
    au.add_argument("action", choices=("install", "remove", "show"))
    au.set_defaults(func=_cmd_autostart)

    sub.add_parser("config", help="show where settings come from and which model serves each task").set_defaults(func=_cmd_config)

    cl = sub.add_parser("clients", help="client rules: who your clients are and how meetings are filed").add_subparsers(dest="ccmd", required=True)
    cl.add_parser("show", help="list clients in the rules file").set_defaults(func=_cmd_clients_show)
    cl.add_parser("init", help="create a starter rules file").set_defaults(func=_cmd_clients_init)
    cl.add_parser("pending", help="list clues the LLM suggests adding").set_defaults(func=_cmd_clients_pending)
    ca = cl.add_parser("accept", help="add suggested clues to the rules file")
    ca.add_argument("ids", nargs="+", type=int)
    ca.add_argument("--as", dest="accept_as", choices=sorted(_ACCEPT_AS), help="which list the clue goes to")
    ca.set_defaults(func=_cmd_clients_decide, decision="accept")
    cr = cl.add_parser("reject", help="discard suggestions; they are not proposed again")
    cr.add_argument("ids", nargs="+", type=int)
    cr.set_defaults(func=_cmd_clients_decide, decision="reject")

    glossary = sub.add_parser("glossary", help="manage transcript term substitutions").add_subparsers(dest="gcmd", required=True)
    ga = glossary.add_parser("add", help="add a substitution (WRONG -> RIGHT)")
    ga.add_argument("wrong", help="incorrect transcription token (case-insensitive match)")
    ga.add_argument("right", help="correct replacement")
    ga.set_defaults(func=_cmd_glossary_add)
    glossary.add_parser("list", help="list all substitutions").set_defaults(func=_cmd_glossary_list)
    gr = glossary.add_parser("remove", help="remove a substitution")
    gr.add_argument("wrong")
    gr.set_defaults(func=_cmd_glossary_remove)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
