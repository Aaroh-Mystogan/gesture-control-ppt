"""Recorder app: a simple form on top of record_own.py - the same questions as the website
(web_recorder/).

  python recorder_app.py

Fill in the name, inside / outside, place name, laptop / phone and signing hand (More options:
lighting, session type, repeats per sign), tick that the consent form is signed, press Start.
The camera window opens (record_own.py): check the framing, press SPACE to start recording.
When it finishes, the session appears in the list at the bottom.

The app only collects the details and launches record_own.py, so the recording and the files
written are exactly those of record_own.py. Train / test is assigned later, not here.
"""
import os
import subprocess
import sys
import threading
from pathlib import Path

import record_own as ro

HERE = Path(__file__).parent

# Labels shown in the form -> values passed to record_own.py (same wording as the website)
LOCATION_LABELS = {"indoor": "Inside (a room)", "outdoor": "Outside"}
DEVICE_LABELS = {"laptop": "Laptop", "phone": "Phone"}
HAND_LABELS = {"right": "Right", "left": "Left"}
LIGHTING_LABELS = {"": "- not sure -", "daylight": "daylight", "indoor": "indoor lights",
                   "dim": "dim", "backlit": "backlit (light behind me)", "mixed": "mixed"}
MODE_LABELS = {"scripted": "Signs + talking (default)",
               "talk": f"Talking only, no signs ({ro.TALK_MINUTES:g} min)"}


def build_argv(v):
    """Form values (dict) -> record_own.py arguments."""
    argv = ["--name", v["name"], "--location", v["location"], "--place", v["place"],
            "--device", v["device"], "--hand", v.get("hand", "right"),
            "--lighting", v.get("lighting", ""), "--mode", v.get("mode", "scripted"),
            "--reps", str(v.get("reps", 3)), "--camera-index", str(v.get("camera_index", 0)),
            "--root", v["root"]]
    if v.get("consent"):
        argv.append("--consent-on-file")
    return argv


def validate(v):
    """-> error message or None, in plain words, checked before launching."""
    if not v.get("consent"):
        return "Tick the consent box: record only after the consent form is signed."
    if not v.get("name", "").strip():
        return "Enter the participant's name."
    if v.get("location") not in ro.LOCATIONS:
        return "Choose where the video is being shot (inside or outside)."
    if not v.get("place", "").strip():
        return "Enter the place name (e.g. dorm room, library 2nd floor)."
    if v.get("device") not in ro.DEVICES:
        return "Choose the device (laptop or phone)."
    try:
        reps = int(v.get("reps", 3))
    except (TypeError, ValueError):
        reps = 0
    if not 1 <= reps <= 6:
        return "Repeats per sign must be between 1 and 6."
    try:
        ro.parse_args(build_argv(v))
    except SystemExit:
        return "Some setting is invalid - see the terminal."
    return None


def session_estimate(v):
    if v.get("mode") == "talk":
        return f"{ro.TALK_MINUTES:g} min of natural talking, no signs"
    try:
        reps = int(v.get("reps", 3))
        sched = ro.make_schedule(list(ro.COMMANDS), reps, 0)
        return f"{len(sched)} signs, about {ro.schedule_length(sched) / 60:.0f} min"
    except (TypeError, ValueError):
        return ""


def run_app(root_dir):
    import tkinter as tk
    from tkinter import messagebox, ttk

    root_dir = Path(root_dir)
    w = tk.Tk()
    w.title("Gesture Recorder")
    w.minsize(620, 640)
    style = ttk.Style(w)
    style.configure("Head.TLabel", font=("Segoe UI", 15, "bold"))
    style.configure("Q.TLabel", font=("Segoe UI", 10, "bold"))
    f = ttk.Frame(w, padding=16)
    f.pack(fill="both", expand=True)

    name, place = tk.StringVar(), tk.StringVar()
    location, device, hand = tk.StringVar(), tk.StringVar(), tk.StringVar(value="right")
    lighting = tk.StringVar(value=LIGHTING_LABELS[""])
    mode = tk.StringVar(value=MODE_LABELS["scripted"])
    reps, cam = tk.StringVar(value="3"), tk.StringVar(value="0")
    consent = tk.BooleanVar(value=False)
    state = {"proc": None}

    def values():
        inv = lambda d, label: next((k for k, x in d.items() if x == label), "")
        return {"name": name.get().strip(), "location": location.get(), "place": place.get().strip(),
                "device": device.get(), "hand": hand.get(),
                "lighting": inv(LIGHTING_LABELS, lighting.get()), "mode": inv(MODE_LABELS, mode.get()),
                "reps": reps.get(), "camera_index": cam.get() or "0", "consent": consent.get(),
                "root": str(root_dir)}

    ttk.Label(f, text="About this recording", style="Head.TLabel").pack(anchor="w", pady=(0, 8))

    ttk.Label(f, text="Your name", style="Q.TLabel").pack(anchor="w")
    e_name = ttk.Entry(f, textvariable=name)
    e_name.pack(fill="x", pady=(2, 10))

    def radio_group(title, var, labels):
        box = ttk.LabelFrame(f, text=title, padding=(10, 4))
        box.pack(fill="x", pady=(0, 10))
        for val, lab in labels.items():
            ttk.Radiobutton(box, text=lab, value=val, variable=var, command=lambda: refresh_hint()).pack(side="left", padx=(0, 18))

    radio_group("Where is this video being shot?", location, LOCATION_LABELS)
    ttk.Label(f, text='Place name  (e.g. "dorm room", "library 2nd floor", "campus lawn")',
              style="Q.TLabel").pack(anchor="w")
    ttk.Entry(f, textvariable=place).pack(fill="x", pady=(2, 10))
    radio_group("Which device are you recording with?", device, DEVICE_LABELS)
    radio_group("Which hand will you sign with?", hand, HAND_LABELS)

    # --- More options (collapsed)
    more = ttk.Frame(f)
    shown = tk.BooleanVar(value=False)
    def toggle():
        shown.set(not shown.get())
        btn_more.configure(text=("▼" if shown.get() else "▶") + " More options")
        if shown.get():
            more.pack(fill="x", after=btn_more, pady=(0, 6))
        else:
            more.pack_forget()
    btn_more = ttk.Button(f, text="▶ More options", command=toggle)
    btn_more.pack(anchor="w", pady=(0, 6))
    for label, var, opts in (("Lighting", lighting, list(LIGHTING_LABELS.values())),
                             ("Session type", mode, list(MODE_LABELS.values()))):
        ttk.Label(more, text=label, style="Q.TLabel").pack(anchor="w")
        cb = ttk.Combobox(more, textvariable=var, values=opts, state="readonly")
        cb.pack(fill="x", pady=(2, 8))
        cb.bind("<<ComboboxSelected>>", lambda _e: refresh_hint())
    ttk.Label(more, text="Repeats per sign", style="Q.TLabel").pack(anchor="w")
    ttk.Spinbox(more, from_=1, to=6, textvariable=reps, width=6, command=lambda: refresh_hint()).pack(anchor="w", pady=(2, 8))
    ttk.Label(more, text="Camera number (0 = built-in; try 1 for an external webcam)",
              style="Q.TLabel").pack(anchor="w")
    ttk.Spinbox(more, from_=0, to=9, textvariable=cam, width=6).pack(anchor="w", pady=(2, 4))

    ttk.Checkbutton(f, text="I have signed the consent form for this study.",
                    variable=consent).pack(anchor="w", pady=(6, 6))

    bar = ttk.Frame(f)
    bar.pack(fill="x", pady=(4, 4))
    start_btn = ttk.Button(bar, text="Continue to camera")
    start_btn.pack(side="left")
    ttk.Button(bar, text="Open recordings folder", command=lambda: open_folder(root_dir)).pack(side="left", padx=8)
    msg = ttk.Label(f, text="", wraplength=580)
    msg.pack(anchor="w", pady=(2, 8))
    ttk.Label(f, text="In the camera window: SPACE = start / pause, x = I missed that sign, "
                      "f = full screen, q = stop and save.", foreground="#666").pack(anchor="w")

    cols = [("session_id", 200), ("name", 110), ("location", 70), ("place", 110),
            ("device", 60), ("mode", 70), ("duration_s", 70), ("status", 80)]
    box = ttk.LabelFrame(f, text="Recorded sessions", padding=4)
    box.pack(fill="both", expand=True, pady=(8, 0))
    tree = ttk.Treeview(box, columns=[c for c, _ in cols], show="headings", height=6)
    for c, wd in cols:
        tree.heading(c, text=c)
        tree.column(c, width=wd, anchor="w")
    tree.pack(fill="both", expand=True)

    def say(text, color="#333"):
        msg.configure(text=text, foreground=color)

    def refresh_hint(*_):
        if state["proc"] is None:
            say(session_estimate(values()))

    def refresh():
        rows = ro.read_index(root_dir)
        tree.delete(*tree.get_children())
        for row in reversed(rows):
            tree.insert("", "end", values=[row.get(c, "") for c, _ in cols])
        refresh_hint()

    def start():
        v = values()
        err = validate(v)
        if err:
            messagebox.showerror("Can't start yet", err)
            return
        cmd = [sys.executable, "-u", str(HERE / "record_own.py")] + build_argv(v)
        start_btn.state(["disabled"])
        say("Camera window is open: check the framing, press SPACE to start recording.", "#06c")
        state["proc"] = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=wait, daemon=True).start()

    def wait():
        out = state["proc"].stdout.read()
        code = state["proc"].wait()
        w.after(0, done, code, out)

    def done(code, out):
        state["proc"] = None
        start_btn.state(["!disabled"])
        lines = [l for l in out.splitlines()
                 if l.strip() and not l.startswith(("INFO", "W0000", "WARNING: All log"))]
        last = next((l for l in reversed(lines) if l.startswith(("saved", "not started"))),
                    lines[-1] if lines else "")
        refresh()
        if code != 0:
            say(f"Recording failed: {last}", "#a33")
            print(out, file=sys.stderr)
        else:
            low = next((l for l in lines if l.startswith("WARNING: below")), "")
            say(f"{last} {low}".strip(), "#a60" if low else "#070")

    start_btn.configure(command=start)
    refresh()
    e_name.focus_set()
    w.mainloop()


def open_folder(root_dir):
    root_dir.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(root_dir)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(root_dir)])


if __name__ == "__main__":
    run_app(ro.DEFAULT_ROOT)
