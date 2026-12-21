"""Tiny local web UI for naming voices.

Serves a single page at http://localhost:<port> listing every pending voice and
every named voice with an embedded HTML5 `<audio>` player. Type a name + click
save → calls VoiceLibrary.promote_pending() which retroactively relabels every
past meeting + future meetings auto-recognize via ECAPA embedding match.

No external deps. Stdlib http.server only.
"""
from __future__ import annotations

import html
import json
import logging
import socket
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .config import CONFIG, Config
from .meeting_dirs import iter_meeting_dirs
from .voice_admin import rescan_meetings
from .voices import VoiceLibrary

log = logging.getLogger(__name__)


def _page_html(cfg: Config, lib: VoiceLibrary, msg: str = "") -> str:
    pending = list(lib.pending)
    known = list(lib.voices)
    rows_pending: list[str] = []
    for pv in pending:
        sample_paths = [cfg.voices_dir / s for s in pv.samples
                        if (cfg.voices_dir / s).exists()]
        source_labels = sorted({str(m.get("label") or "").strip() for m in pv.meetings if str(m.get("label") or "").strip()})
        source_label_text = ", ".join(html.escape(x) for x in source_labels)
        source_label_html = f'<div class="source-labels">was {source_label_text}</div>' if source_label_text else ""
        placeholder = "real name"
        if len(source_labels) == 1 and not source_labels[0].startswith("voice_"):
            placeholder = f"confirm: {source_labels[0]}"
        meetings = ", ".join(html.escape(Path(m["path"]).name) for m in pv.meetings[:3])
        more = "" if len(pv.meetings) <= 3 else f" (+{len(pv.meetings) - 3} more)"
        clips_html: list[str] = []
        for sp in sample_paths[:4]:
            rel = sp.relative_to(cfg.voices_dir).as_posix()
            clips_html.append(
                f'<audio controls preload="none" src="/clip/{html.escape(rel)}"></audio>'
            )
        clips = "".join(clips_html) if clips_html else '<span class="muted">no clip on disk</span>'
        rows_pending.append(f"""
<tr>
  <td data-label="ID"><code>{html.escape(pv.id)}</code>{source_label_html}</td>
  <td data-label="Meetings">{len(pv.meetings)}</td>
  <td data-label="Samples">{len(pv.samples)}</td>
  <td data-label="Listen"><div class="clips">{clips}</div></td>
  <td data-label="Name them">
    <form method="post" action="/name" class="inline-form">
      <input type="hidden" name="id" value="{html.escape(pv.id)}">
      <input name="name" placeholder="{html.escape(placeholder)}" required list="known-names">
      <button type="submit">Save</button>
    </form>
    <form method="post" action="/discard_pending" class="mini-form"
          onsubmit="return confirm('Discard {html.escape(pv.id)} and delete its clip(s)?');">
      <input type="hidden" name="id" value="{html.escape(pv.id)}">
      <button type="submit" class="danger subtle">Discard</button>
    </form>
  </td>
  <td data-label="First meetings" class="meetings">{meetings}{more}</td>
</tr>""")
    rows_known: list[str] = []
    for v in known:
        sample_paths = [cfg.voices_dir / s for s in v.samples
                        if (cfg.voices_dir / s).exists()]
        clips_html_k: list[str] = []
        for sp in sample_paths[:2]:
            rel = sp.relative_to(cfg.voices_dir).as_posix()
            clips_html_k.append(
                f'<audio controls preload="none" src="/clip/{html.escape(rel)}"></audio>'
            )
        clips = "".join(clips_html_k) if clips_html_k else '<span class="muted">no clip on disk</span>'
        rows_known.append(f"""
<tr>
  <td data-label="Name"><strong>{html.escape(v.name)}</strong></td>
  <td data-label="Samples">{len(v.samples)}</td>
  <td data-label="Listen"><div class="clips">{clips}</div></td>
  <td data-label="Actions">
    <form method="post" action="/rename" class="inline-form">
      <input type="hidden" name="old_name" value="{html.escape(v.name)}">
      <input name="new_name" placeholder="rename to" required>
      <button type="submit">Rename</button>
    </form>
    <form method="post" action="/delete" class="mini-form"
          onsubmit="return confirm('Remove voice {html.escape(v.name)}? (Past meetings keep the name in their transcripts.)');">
      <input type="hidden" name="name" value="{html.escape(v.name)}">
      <button type="submit" class="danger subtle">Delete</button>
    </form>
  </td>
</tr>""")
    msg_html = f'<div class="msg">{html.escape(msg)}</div>' if msg else ""
    known_options = "".join(f'<option value="{html.escape(v.name)}"></option>' for v in known)
    return f"""<!doctype html>
<html><head>
<meta charset="utf-8">
<title>meeting_summarizer · voices</title>
<style>
  :root {{
    --ink: #17211c;
    --muted: #65716b;
    --line: #d9dfdc;
    --panel: #ffffff;
    --surface: #f3f5f2;
    --accent: #1f6b52;
    --accent-soft: #dceee7;
    --danger: #9d3328;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    color: var(--ink);
    background: var(--surface);
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }}
  main {{ max-width: 1280px; margin: 0 auto; padding: 22px; }}
  header {{
    display: flex;
    justify-content: space-between;
    align-items: end;
    gap: 16px;
    margin-bottom: 14px;
  }}
  h1 {{ font-size: 1.35rem; line-height: 1.1; margin: 0; letter-spacing: 0; }}
  h2 {{ font-size: 0.92rem; margin: 24px 0 8px; letter-spacing: 0; }}
  .stats {{ display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end; }}
  .stat {{
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 7px 10px;
    min-width: 86px;
  }}
  .stat b {{ display: block; font-size: 1.08rem; }}
  .stat span {{ color: var(--muted); font-size: 0.76rem; }}
  .actions {{
    display: grid;
    grid-template-columns: 1.4fr 1fr;
    gap: 10px;
    margin: 12px 0 18px;
  }}
  .action {{
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 12px;
  }}
  .action-title {{ font-weight: 700; margin-bottom: 8px; }}
  .row {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }}
  label {{ color: var(--muted); font-size: 0.86rem; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 8px;
    overflow: hidden;
  }}
  th, td {{
    padding: 10px 12px;
    border-bottom: 1px solid var(--line);
    text-align: left;
    vertical-align: middle;
    font-size: 0.9rem;
  }}
  tr:last-child td {{ border-bottom: 0; }}
  th {{
    background: #e9eeeb;
    font-weight: 700;
    font-size: 0.72rem;
    text-transform: uppercase;
    color: #445049;
  }}
  input[type="text"], input:not([type]) {{
    padding: 7px 9px;
    border: 1px solid #b8c2bd;
    border-radius: 6px;
    font-size: 0.9rem;
    min-width: 150px;
  }}
  button {{
    padding: 7px 11px;
    border: 1px solid var(--accent);
    background: var(--accent);
    color: white;
    border-radius: 6px;
    cursor: pointer;
    font-weight: 700;
    font-size: 0.84rem;
  }}
  button:hover {{ filter: brightness(0.96); }}
  button.subtle {{ background: white; color: var(--ink); border-color: #aeb8b3; }}
  button.danger {{ border-color: var(--danger); color: var(--danger); }}
  button.danger:not(.subtle) {{ background: var(--danger); color: white; }}
  audio {{ width: 230px; height: 32px; vertical-align: middle; }}
  code {{ background: var(--accent-soft); padding: 2px 6px; border-radius: 4px; font-size: 0.85rem; }}
  .source-labels {{ margin-top: 5px; color: var(--muted); font-size: 0.78rem; max-width: 130px; overflow-wrap: anywhere; }}
  .clips {{ display: flex; flex-wrap: wrap; gap: 5px; max-width: 500px; }}
  .inline-form {{ display: flex; gap: 6px; align-items: center; }}
  .mini-form {{ margin-top: 5px; }}
  td, .meetings {{ overflow-wrap: anywhere; word-break: break-word; }}
  .meetings, .muted {{ color: var(--muted); font-size: 0.84rem; }}
  .msg {{ background: var(--accent-soft); border: 1px solid #9cc7b7; padding: 10px 12px; border-radius: 8px; margin: 10px 0 14px; }}
  .empty {{ color: var(--muted); font-style: italic; padding: 14px; }}
  @media (max-width: 860px) {{
    main {{ padding: 14px; }}
    header, .actions {{ display: block; }}
    .stats {{ justify-content: flex-start; margin-top: 12px; }}
    .action {{ margin-bottom: 10px; }}
    .action .row {{ display: grid; grid-template-columns: 1fr; gap: 8px; }}
    .action .row button {{ width: max-content; }}
    table, thead, tbody, tr, th, td {{ display: block; width: 100%; }}
    thead {{ display: none; }}
    tr {{ border-bottom: 1px solid var(--line); }}
    td {{ border-bottom: 0; padding: 8px 10px; }}
    td::before {{
      content: attr(data-label);
      display: block;
      color: var(--muted);
      font-size: 0.7rem;
      font-weight: 700;
      text-transform: uppercase;
      margin-bottom: 3px;
    }}
    audio {{ width: 100%; max-width: 320px; }}
  }}
</style>
</head><body>
<main>
<header>
  <h1>meeting_summarizer voices</h1>
  <div class="stats">
    <div class="stat"><b>{len(pending)}</b><span>pending</span></div>
    <div class="stat"><b>{len(known)}</b><span>known</span></div>
    <div class="stat"><b>{sum(len(v.samples) for v in known)}</b><span>samples</span></div>
  </div>
</header>
{msg_html}

<section class="actions">
  <form class="action" method="post" action="/rescan">
    <div class="action-title">Rescan meetings</div>
    <div class="row">
      <label><input type="checkbox" name="include_named" value="1" checked> include named labels</label>
      <label><input type="checkbox" name="separate" value="1" checked> one row per clip</label>
      <button type="submit">Rescan</button>
    </div>
  </form>
  <form class="action" method="post" action="/reset"
        onsubmit="return confirm('Reset active voice library? A backup is created first.');">
    <div class="action-title">Reset active library</div>
    <div class="row">
      <input name="confirm" placeholder="type RESET" autocomplete="off">
      <button type="submit" class="danger">Reset</button>
    </div>
  </form>
</section>

<datalist id="known-names">{known_options}</datalist>

<h2>Pending ({len(pending)})</h2>
<table>
  <thead><tr><th>ID</th><th>Meetings</th><th>Samples</th><th>Listen</th><th>Name them</th><th>First meetings</th></tr></thead>
  <tbody>
{''.join(rows_pending) if rows_pending else '<tr><td colspan="6" class="empty">(none — all voices are named)</td></tr>'}
  </tbody>
</table>

<h2>Known ({len(rows_known)})</h2>
<table>
  <thead><tr><th>Name</th><th>Samples</th><th>Listen</th><th></th></tr></thead>
  <tbody>
{''.join(rows_known) if rows_known else '<tr><td colspan="4" class="empty">(no named voices yet)</td></tr>'}
  </tbody>
</table>
</main>
</body></html>
"""


class _Handler(BaseHTTPRequestHandler):
    cfg: Config = CONFIG  # set by run()

    def log_message(self, format, *args):  # quieter http.server
        log.debug("%s - %s", self.address_string(), format % args)

    def _send(self, status: int, content_type: str, body: bytes,
              extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, msg: str = "") -> None:
        lib = VoiceLibrary(self.cfg)
        body = _page_html(self.cfg, lib, msg).encode("utf-8")
        self._send(200, "text/html; charset=utf-8", body)

    def _send_redirect(self, location: str = "/", msg: str = "") -> None:
        if msg:
            sep = "&" if "?" in location else "?"
            location = f"{location}{sep}msg={urllib.parse.quote(msg)}"
        self.send_response(303)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _read_form(self) -> dict[str, str]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8") if length else ""
        return {k: v[0] for k, v in urllib.parse.parse_qs(raw, keep_blank_values=True).items()}

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path == "/" or path == "/index.html":
            params = urllib.parse.parse_qs(parsed.query)
            self._send_html((params.get("msg") or [""])[0])
            return
        if path.startswith("/clip/"):
            rel = urllib.parse.unquote(path[len("/clip/"):])
            base = self.cfg.voices_dir.resolve()
            target = (base / rel).resolve()
            try:
                target.relative_to(base)
            except ValueError:
                self._send(403, "text/plain", b"forbidden")
                return
            if not target.exists() or not target.is_file():
                self._send(404, "text/plain", b"not found")
                return
            data = target.read_bytes()
            self._send(200, "audio/wav", data)
            return
        self._send(404, "text/plain", b"not found")

    def do_POST(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        form = self._read_form()
        lib = VoiceLibrary(self.cfg)

        if path == "/name":
            vid = form.get("id", "").strip()
            name = form.get("name", "").strip()
            if not vid or not name:
                self._send_redirect("/")
                return
            pv = next((p for p in lib.pending if p.id == vid), None)
            if pv is None:
                self._send_redirect("/")
                return
            meetings = list(pv.meetings)
            try:
                voice = lib.promote_pending(vid, name)
            except Exception as e:
                log.exception("promote_pending failed")
                self._send_html(f"error: {e}")
                return
            # Retroactive relabel of past meeting transcripts + meta. The pending
            # voice has no `label` field; meetings dicts each carry their per-meeting
            # label (e.g. the speaker tag they got in that transcript).
            touched = _retroactive_relabel(meetings, vid, name)
            log.info("named %s → %r; relabeled %d past meetings", vid, name, touched)
            self._send_redirect("/", f"named {vid} as {name}; updated {touched} meetings")
            return

        if path == "/delete":
            name = form.get("name", "").strip()
            if name:
                lib.remove(name)
                log.info("removed voice %r", name)
            self._send_redirect("/", f"deleted {name}" if name else "")
            return

        if path == "/rename":
            old_name = form.get("old_name", "").strip()
            new_name = form.get("new_name", "").strip()
            if not old_name or not new_name or old_name == new_name:
                self._send_redirect("/")
                return
            if lib.rename(old_name, new_name):
                touched = _retroactive_relabel_name(self.cfg, old_name, new_name)
                log.info("renamed voice %r → %r; relabeled %d meetings", old_name, new_name, touched)
                self._send_redirect("/", f"renamed {old_name} to {new_name}; updated {touched} meetings")
            else:
                self._send_redirect("/", "rename skipped")
            return

        if path == "/discard_pending":
            vid = form.get("id", "").strip()
            if vid:
                _discard_pending(self.cfg, vid)
                log.info("discarded pending %r", vid)
            self._send_redirect("/", f"discarded {vid}" if vid else "")
            return

        if path == "/reset":
            confirm = form.get("confirm", "").strip()
            if confirm != "RESET":
                self._send_redirect("/", "reset skipped: type RESET")
                return
            info = lib.reset(backup=True, delete_samples=True)
            msg = (
                f"reset active library: known={info['known']} pending={info['pending']} "
                f"samples={info['samples']} pending_samples={info['pending_samples']}"
            )
            log.info("%s backup=%s", msg, info["backup_dir"])
            self._send_redirect("/", msg)
            return

        if path == "/rescan":
            include_named = form.get("include_named") == "1"
            separate = form.get("separate") == "1"
            report = rescan_meetings(self.cfg, include_named=include_named, separate=separate)
            if report.missing_root:
                self._send_redirect("/", f"no meetings folder: {self.cfg.storage_root}")
                return
            msg = (
                f"rescanned {report.seen} clusters; pending +{report.registered}; "
                f"duplicates {report.skipped_duplicate}; named skipped {report.skipped_named}"
            )
            log.info(msg)
            self._send_redirect("/", msg)
            return

        self._send(404, "text/plain", b"not found")


def _retroactive_relabel(meetings: list[dict], vid: str, new_name: str) -> int:
    """Walk past meeting folders and replace `voice_N` (and the per-meeting label)
    with the new name in transcript files and meta.json. Returns count of meetings
    touched."""
    touched = 0
    for m in meetings:
        mpath = Path(m["path"])
        if not mpath.exists():
            continue
        replacements = [vid, m.get("label") or ""]
        any_change = False
        for fname in ("transcript.md", "transcript.redacted.md", "bosnian_transcription.md"):
            f = mpath / fname
            if not f.exists():
                continue
            text = f.read_text(encoding="utf-8")
            new_text = text
            for old in replacements:
                if old and old != new_name and old in new_text:
                    new_text = new_text.replace(old, new_name)
            if new_text != text:
                f.write_text(new_text, encoding="utf-8")
                any_change = True
        meta = mpath / "meta.json"
        if meta.exists():
            try:
                md = json.loads(meta.read_text(encoding="utf-8"))
                changed = False
                for entry in md.get("speakers", []) + md.get("voice_clips", []):
                    if entry.get("label") in (vid, m.get("label")):
                        entry["label"] = new_name
                        changed = True
                if changed:
                    meta.write_text(json.dumps(md, indent=2), encoding="utf-8")
                    any_change = True
            except json.JSONDecodeError:
                pass
        if any_change:
            touched += 1
    return touched


def _retroactive_relabel_name(cfg: Config, old_name: str, new_name: str) -> int:
    """Walk every meeting folder under cfg.storage_root, replace `old_name` with
    `new_name` in transcript files and meta.json. Word-boundary safe via plain
    string replace (the names don't share substrings with whisper jargon)."""
    import re as _re
    root = cfg.storage_root
    if not root.exists():
        return 0
    pattern = _re.compile(rf"\b{_re.escape(old_name)}\b")
    touched = 0
    for mdir in iter_meeting_dirs(root):
        any_change = False
        for fname in ("transcript.md", "transcript.redacted.md", "bosnian_transcription.md"):
            f = mdir / fname
            if not f.exists():
                continue
            text = f.read_text(encoding="utf-8")
            new_text = pattern.sub(new_name, text)
            if new_text != text:
                f.write_text(new_text, encoding="utf-8")
                any_change = True
        meta = mdir / "meta.json"
        if meta.exists():
            try:
                md = json.loads(meta.read_text(encoding="utf-8"))
                changed = False
                for key in ("speakers", "voice_clips"):
                    for entry in md.get(key, []):
                        if entry.get("label") == old_name:
                            entry["label"] = new_name
                            changed = True
                if changed:
                    meta.write_text(json.dumps(md, indent=2), encoding="utf-8")
                    any_change = True
            except json.JSONDecodeError:
                pass
        if any_change:
            touched += 1
    return touched


def _discard_pending(cfg: Config, vid: str) -> None:
    """Remove a pending voice and its sample clips from disk."""
    pf = cfg.voices_dir / "pending.json"
    if not pf.exists():
        return
    db = json.loads(pf.read_text(encoding="utf-8"))
    kept = []
    for entry in db.get("voices", []):
        if entry.get("id") == vid:
            for s in entry.get("samples", []):
                p = cfg.voices_dir / s
                try:
                    p.unlink()
                except OSError:
                    pass
        else:
            kept.append(entry)
    db["voices"] = kept
    pf.write_text(json.dumps(db, indent=2), encoding="utf-8")


def run(cfg: Config = CONFIG, port: int = 8765, open_browser: bool = True) -> int:
    """Start the local voice-naming UI. Blocks until killed."""
    _Handler.cfg = cfg
    bind = ("127.0.0.1", port)
    try:
        server = ThreadingHTTPServer(bind, _Handler)
    except OSError as e:
        print(f"could not bind {bind[0]}:{bind[1]}: {e}", flush=True)
        return 2
    url = f"http://{bind[0]}:{port}/"
    print(f"voices web UI → {url}  (Ctrl+C to stop)")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        server.server_close()
    return 0
