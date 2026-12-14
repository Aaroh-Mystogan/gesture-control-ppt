"""Import sessions recorded with the website (web_recorder/) into recordings/, in the same
format as record_own.py, so every later step treats web and desktop recordings the same.

  python import_web_sessions.py --src "G:\\My Drive\\Gesture recordings"      # Drive for desktop
  python import_web_sessions.py --src "C:\\Users\\me\\Downloads"              # downloaded files
  python import_web_sessions.py --src ... --dry-run                         # just list

Accepted source layouts (mixed is fine):
  <src>/<session_id>/video.mp4|webm + session.json      (Google Drive upload folders)
  <src>/<session_id>.mp4|webm + <session_id>.json       (files downloaded from the website)

For each new session it writes recordings/<session_id>/:
  video.mp4 / video.webm   copied unchanged (raw, un-mirrored, no audio)
  frames.csv               frame -> t, read from the video's own timestamps
  events.csv               prompt_on / prompt_off / mark_bad with t and frame (+ session_start/end)
  meta.json                record_own-style metadata + source: web_recorder (+ original web meta)
  landmarks_preview.json   the browser's preview landmarks and pen events (not for training)
and adds a row to recordings/sessions.csv. Sessions already imported are skipped.
"""
import argparse
import bisect
import csv
import json
import shutil
import sys
from pathlib import Path

import cv2

import record_own as ro

VIDEO_EXT = (".mp4", ".webm")


def find_sessions(src):
    """-> list of (session_json_path, video_path)."""
    src = Path(src)
    out = []
    for js in sorted(src.rglob("*.json")):
        if js.name == "session.json":
            vids = [p for p in js.parent.iterdir() if p.suffix.lower() in VIDEO_EXT and p.stem == "video"]
        else:
            vids = [js.with_suffix(e) for e in VIDEO_EXT if js.with_suffix(e).exists()]
        if not vids:
            continue
        try:
            data = json.loads(js.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and "meta" in data and "events" in data:
            out.append((js, vids[0]))
    return out


def frame_times(video_path):
    """Per-frame timestamps (s) from the container. Browser recordings have variable frame
    rate, so the real timestamps matter. Falls back to an even spacing if they are missing."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video_path}")
    times, size = [], None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if size is None:
            size = [frame.shape[1], frame.shape[0]]
        times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    if len(times) > 1 and (max(times) <= 0 or any(b < a for a, b in zip(times, times[1:]))):
        times = [i / fps for i in range(len(times))]                       # no usable timestamps
    if times:
        t0 = times[0]
        times = [round(t - t0, 4) for t in times]
    return times, size


def build_events(web_events, times, duration):
    """Web events (t in s since video start) -> record_own events with the frame on screen."""
    def frame_at(t):
        return max(0, bisect.bisect_right(times, t + 1e-6) - 1) if times else 0
    ev = [{"t": 0.0, "frame": 0, "event": "session_start", "label": "", "prompt": ""}]
    for e in web_events:
        idx = e.get("prompt", -1)
        ev.append({"t": round(float(e["t"]), 4), "frame": frame_at(float(e["t"])), "event": e["event"],
                   "label": e.get("label", ""), "prompt": "" if idx is None or idx < 0 else idx})
    ev.append({"t": round(duration, 4), "frame": max(0, len(times) - 1), "event": "session_end",
               "label": "", "prompt": ""})
    return ev


def import_one(js, video, root, dry_run=False):
    data = json.loads(js.read_text(encoding="utf-8"))
    wm = data["meta"]
    sid = wm["session_id"]
    out = Path(root) / sid
    if out.exists() or any(r.get("session_id") == sid for r in ro.read_index(root)):
        return sid, "skipped (already imported)"
    if dry_run:
        return sid, f"would import ({wm.get('participant_name', '')}, {wm.get('location', '')}, {wm.get('place', '')})"
    times, size = frame_times(video)
    if not times:
        return sid, "skipped (video has no frames)"
    duration = times[-1]
    events = build_events(data.get("events", []), times, duration)
    bad = sorted({e["prompt"] for e in events if e["event"] == "mark_bad" and e["prompt"] != ""})
    status = {"complete": "complete", "stopped_early": "stopped"}.get(wm.get("status"), wm.get("status", ""))
    mode = "talk" if wm.get("mode") == "talk" else "scripted"

    out.mkdir(parents=True)
    vname = "video" + video.suffix.lower()
    shutil.copy2(video, out / vname)
    with open(out / "frames.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t"])
        w.writerows(enumerate(times))
    with open(out / "events.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["t", "frame", "event", "label", "prompt"])
        w.writeheader()
        w.writerows(events)
    meta = {
        "session_id": sid, "source": "web_recorder",
        "name": wm.get("participant_name", ""), "participant_id": wm.get("participant_id", ""),
        "location": wm.get("location", ""), "place": wm.get("place", ""), "device": wm.get("device", ""),
        "hand": wm.get("hand", ""), "lighting": wm.get("lighting", ""), "mode": mode, "reps": wm.get("reps"),
        "consent_on_file": bool(wm.get("consent_confirmed")), "started": wm.get("started", ""),
        "planned_duration_s": wm.get("planned_duration_s"), "schedule_seed": wm.get("seed"),
        "schedule": data.get("schedule", []),
        "gestures": {g: {"prompt": ro.GESTURES[g][0], "instruction": ro.GESTURES[g][1],
                         "model_class": ro.GESTURES[g][2]} for g in ro.COMMANDS},
        "frames_mirrored": False, "video": vname, "resolution": size,
        "status": status, "duration_s": round(duration, 3), "n_frames": len(times),
        "measured_fps": round((len(times) - 1) / max(duration, 1e-6), 2),
        "marked_bad": bad,
        "preview_landmarks": "landmarks_preview.json",
        "web_meta": wm,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "landmarks_preview.json").write_text(json.dumps(
        {"format": wm.get("landmark_format", ""), "landmarks": data.get("landmarks", []),
         "pen_events": data.get("pen_events", [])}), encoding="utf-8")
    ro.append_index(root, {**meta, "path": sid,
                           "n_prompts": sum(e["event"] == "prompt_on" for e in events),
                           "n_marked_bad": len(bad)})
    note = "" if meta["measured_fps"] >= 20 else f"  WARNING: only {meta['measured_fps']} fps"
    return sid, f"imported: {meta['name']}, {meta['location']} / {meta['place']}, {meta['device']}, " \
                f"{duration:.0f} s, {len(times)} frames{note}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, help="Drive folder or a folder of downloaded files")
    ap.add_argument("--root", default=str(ro.DEFAULT_ROOT))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    found = find_sessions(args.src)
    if not found:
        sys.exit(f"no web sessions found in {args.src}")
    n_new = 0
    for js, video in found:
        try:
            sid, msg = import_one(js, video, args.root, args.dry_run)
        except Exception as e:                       # one bad session must not stop the rest
            sid, msg = js.parent.name, f"FAILED: {e}"
        n_new += msg.startswith("imported")
        print(f"{sid}: {msg}")
    print(f"{n_new} new session(s) imported into {args.root}" if not args.dry_run else "dry run - nothing written")


if __name__ == "__main__":
    main()
