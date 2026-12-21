"""The meeting details window: tick clients and people, write a note.

Opened from the top bar icon (tray.py) or with `meeting-summarizer details` while
a recording runs. Clients and their people come from the client rules file. What
is saved goes to the recording's details file (details.py) and can be changed
until the recording stops.
"""
from __future__ import annotations

import sys
from pathlib import Path

from . import details as meeting_details
from .clients import ClientRules, ClientRulesError, load as load_rules
from .config import CONFIG, Config


def people_in_order(rules: ClientRules, chosen_clients: list[str], extra: tuple[str, ...] = ()) -> list[str]:
    """Everyone who can be ticked: people of the chosen clients first, then the
    people of the other clients, then names that are not in the rules file."""
    out: list[str] = []
    ordered = [rules.get(c) for c in chosen_clients] + [p for p in rules.profiles if p.slug not in chosen_clients]
    for profile in ordered:
        for name in (profile.people if profile else ()):
            if name not in out:
                out.append(name)
    out += [name for name in extra if name not in out]
    return out


def run(cfg: Config = CONFIG) -> int:
    try:
        import tkinter as tk
        from tkinter import messagebox, ttk
    except ImportError:
        print("the meeting details window needs tkinter (Linux: `sudo apt install python3-tk`)", file=sys.stderr)
        return 2
    try:
        target = meeting_details.active_sidecar(Path(cfg.session_file))
        if target is None:
            print("no recording is running; meeting details are set while recording", file=sys.stderr)
            return 1
        rules = load_rules(cfg.clients_file)
        saved = meeting_details.load(target)
    except (meeting_details.DetailsError, ClientRulesError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    root = tk.Tk()
    root.title("Meeting details")
    root.minsize(380, 460)
    root.attributes("-topmost", True)
    frame = ttk.Frame(root, padding=14)
    frame.pack(fill="both", expand=True)
    frame.columnconfigure(0, weight=1)

    chosen_clients: list[str] = [c for c in saved.clients]  # tick order; the first is the folder
    chosen_people: list[str] = list(saved.people)
    client_vars: dict[str, tk.BooleanVar] = {}
    client_boxes: dict[str, ttk.Checkbutton] = {}

    def _scroll_list(row: int, height: int) -> ttk.Frame:
        outer = ttk.Frame(frame)
        outer.grid(row=row, column=0, sticky="nsew", pady=(2, 10))
        outer.columnconfigure(0, weight=1)
        canvas = tk.Canvas(outer, height=height, highlightthickness=0)
        bar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas)
        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=bar.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        bar.grid(row=0, column=1, sticky="ns")
        return inner

    ttk.Label(frame, text="Clients").grid(row=0, column=0, sticky="w")
    clients_box = _scroll_list(1, 120)
    ttk.Label(frame, text="People").grid(row=2, column=0, sticky="w")
    people_box = _scroll_list(3, 140)

    def _client_label(slug: str) -> str:
        # Several clients ticked: mark the one the meeting is filed under.
        return f"{slug}  ·  folder" if len(chosen_clients) > 1 and chosen_clients[0] == slug else slug

    def _draw_people() -> None:
        for child in people_box.winfo_children():
            child.destroy()
        for name in people_in_order(rules, chosen_clients, tuple(chosen_people)):
            var = tk.BooleanVar(value=name in chosen_people)

            def _toggle(n: str = name, v: tk.BooleanVar = var) -> None:
                if v.get() and n not in chosen_people:
                    chosen_people.append(n)
                elif not v.get() and n in chosen_people:
                    chosen_people.remove(n)

            ttk.Checkbutton(people_box, text=name, variable=var, command=_toggle).pack(anchor="w")

    def _toggle_client(slug: str) -> None:
        if client_vars[slug].get() and slug not in chosen_clients:
            chosen_clients.append(slug)
        elif not client_vars[slug].get() and slug in chosen_clients:
            chosen_clients.remove(slug)
        for s, box in client_boxes.items():
            box.configure(text=_client_label(s))
        _draw_people()

    # A client saved earlier but since removed from the rules file stays listed.
    for slug in [*rules.slugs, *[c for c in chosen_clients if c not in rules.slugs]]:
        client_vars[slug] = tk.BooleanVar(value=slug in chosen_clients)
        box = ttk.Checkbutton(clients_box, text=_client_label(slug), variable=client_vars[slug],
                              command=lambda s=slug: _toggle_client(s))
        box.pack(anchor="w")
        client_boxes[slug] = box
    _draw_people()

    add_row = ttk.Frame(frame)
    add_row.grid(row=4, column=0, sticky="ew", pady=(0, 10))
    add_row.columnconfigure(0, weight=1)
    new_person = ttk.Entry(add_row)
    new_person.grid(row=0, column=0, sticky="ew", padx=(0, 6))

    def _add_person(_event: object = None) -> None:
        name = " ".join(new_person.get().split())
        if name and name not in chosen_people:
            chosen_people.append(name)
        new_person.delete(0, "end")
        _draw_people()

    new_person.bind("<Return>", _add_person)
    ttk.Button(add_row, text="Add person", command=_add_person).grid(row=0, column=1)

    ttk.Label(frame, text="Note").grid(row=5, column=0, sticky="w")
    note = tk.Text(frame, height=5, wrap="word")
    note.grid(row=6, column=0, sticky="nsew", pady=(2, 12))
    note.insert("1.0", saved.note)
    frame.rowconfigure(6, weight=1)

    def _save() -> None:
        try:
            # The recording may have stopped, or a new one started, while the window was open.
            if meeting_details.active_sidecar(Path(cfg.session_file)) != target:
                raise meeting_details.DetailsError("this recording has stopped; the details were not saved")
            meeting_details.save(target, meeting_details.build(chosen_clients, chosen_people, note.get("1.0", "end")))
        except (meeting_details.DetailsError, OSError) as exc:
            messagebox.showerror("Meeting details", str(exc), parent=root)
            return
        root.destroy()

    buttons = ttk.Frame(frame)
    buttons.grid(row=7, column=0, sticky="e")
    ttk.Button(buttons, text="Cancel", command=root.destroy).pack(side="left", padx=(0, 6))
    ttk.Button(buttons, text="Save", command=_save).pack(side="left")

    root.mainloop()
    return 0
