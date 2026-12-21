"""Talk to the running daemon: toggle, pause, stop, remind, ping.

The daemon listens on a localhost port and writes the port and a random token to
`control.json` in its state folder (readable by the user only). This replaces
Unix signals, which Windows does not have, with one mechanism for every system.
"""
from __future__ import annotations

import json
import logging
import os
import secrets
import socket
import threading
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

COMMANDS = ("ping", "toggle", "pause", "stop", "remind")


def control_file(state_dir: Path) -> Path:
    return state_dir / "control.json"


class ControlServer:
    def __init__(self, state_dir: Path, handlers: dict[str, Callable[[], None]]):
        self._file = control_file(state_dir)
        self._handlers = handlers
        self._token = secrets.token_hex(16)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(4)
        self._sock.settimeout(0.5)  # so the serving thread notices close()
        self._closed = False

    def start(self) -> None:
        port = self._sock.getsockname()[1]
        tmp = self._file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"port": port, "token": self._token, "pid": os.getpid()}), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, self._file)
        threading.Thread(target=self._serve, name="ms-control", daemon=True).start()
        log.info("control channel on 127.0.0.1:%d", port)

    def _serve(self) -> None:
        while not self._closed:
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with conn:
                try:
                    conn.settimeout(3.0)
                    msg = json.loads(conn.recv(4096).decode("utf-8"))
                    cmd = msg.get("cmd")
                    if not secrets.compare_digest(str(msg.get("token", "")), self._token):
                        reply = {"ok": False, "error": "bad token"}
                    elif cmd == "ping":
                        reply = {"ok": True, "pid": os.getpid()}
                    elif cmd in self._handlers:
                        # Run off this thread: a handler may stop the daemon.
                        threading.Thread(target=self._handlers[cmd], name=f"ms-control-{cmd}", daemon=True).start()
                        reply = {"ok": True, "pid": os.getpid()}
                    else:
                        reply = {"ok": False, "error": f"unknown command {cmd!r}"}
                    conn.sendall(json.dumps(reply).encode("utf-8"))
                except Exception:
                    log.warning("control request failed", exc_info=True)

    def close(self) -> None:
        self._closed = True
        try:
            self._sock.close()
        except OSError:
            pass
        try:
            self._file.unlink(missing_ok=True)
        except OSError:
            pass


def send(state_dir: Path, cmd: str, timeout: float = 3.0) -> dict | None:
    """Send one command. Returns the daemon's reply, or None when no daemon answers."""
    if cmd not in COMMANDS:
        raise ValueError(f"unknown control command {cmd!r}")
    try:
        info = json.loads(control_file(state_dir).read_text(encoding="utf-8"))
        with socket.create_connection(("127.0.0.1", int(info["port"])), timeout=timeout) as s:
            s.sendall(json.dumps({"cmd": cmd, "token": info["token"]}).encode("utf-8"))
            s.settimeout(timeout)
            return json.loads(s.recv(4096).decode("utf-8"))
    except (OSError, ValueError, KeyError):
        return None
