"""Top bar icon on Linux. Runs as its own script, with a Python that has GTK
(PyGObject) and AppIndicator; it imports nothing from meeting_summarizer, because
that Python is usually the system one, not the one the program is installed in.

    python tray_gtk.py --check
    python tray_gtk.py SESSION_FILE PARENT_PID COMMAND_JSON

The icon shows while SESSION_FILE exists (a recording is running). Its menu entry
runs COMMAND_JSON, the command that opens the meeting details window. The script
ends when the process PARENT_PID is gone.
"""
import json
import os
import subprocess
import sys

import gi

gi.require_version("Gtk", "3.0")
try:
    gi.require_version("AyatanaAppIndicator3", "0.1")
    from gi.repository import AyatanaAppIndicator3 as AppIndicator
except (ValueError, ImportError):
    gi.require_version("AppIndicator3", "0.1")
    from gi.repository import AppIndicator3 as AppIndicator
from gi.repository import GLib, Gtk


def main(argv):
    if argv[1:] == ["--check"]:
        return 0
    session_file, parent_pid, command = argv[1], int(argv[2]), json.loads(argv[3])
    indicator = AppIndicator.Indicator.new(
        "meeting-summarizer", "media-record", AppIndicator.IndicatorCategory.APPLICATION_STATUS,
    )
    indicator.set_title("Meeting details")
    menu = Gtk.Menu()
    item = Gtk.MenuItem(label="Client, people, note…")
    item.connect("activate", lambda *_: subprocess.Popen(command))
    menu.append(item)
    menu.show_all()
    indicator.set_menu(menu)

    def tick():
        try:
            os.kill(parent_pid, 0)
        except ProcessLookupError:
            Gtk.main_quit()
            return False
        except PermissionError:
            pass
        active = os.path.exists(session_file)
        indicator.set_status(AppIndicator.IndicatorStatus.ACTIVE if active else AppIndicator.IndicatorStatus.PASSIVE)
        return True

    tick()
    GLib.timeout_add(500, tick)
    Gtk.main()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
