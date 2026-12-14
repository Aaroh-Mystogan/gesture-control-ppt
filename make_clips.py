"""Cut recordings into short gesture clips (and optional compressed full sessions) with ffmpeg.

  python make_clips.py                       # clips of every complete prompt, +-1 s, in own_data/clips/
  python make_clips.py --person aaroh-verma  # only one person (their consent covers it)
  python make_clips.py --full aaroh-verma    # also a compressed copy of that person's full sessions

Uses events.csv (prompt_on / prompt_off) written by the recorder / import_web_sessions.py.
Clips are re-encoded (720p, no audio) so the cut is frame-accurate. Needs ffmpeg on PATH.
"""
import argparse, csv, json, subprocess
from pathlib import Path

HERE = Path(__file__).parent


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE / "recordings"))
    ap.add_argument("--out", default=str(HERE / "own_data" / "clips"))
    ap.add_argument("--person", default="", help="only this participant id")
    ap.add_argument("--pad", type=float, default=1.0, help="seconds kept before / after each prompt")
    ap.add_argument("--full", default="", help="participant id whose full sessions are also compressed")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    n = 0
    for d in sorted(Path(args.root).iterdir()):
        if not (d / "events.csv").exists() or not (d / "video.mp4").exists():
            continue
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        pid = meta.get("participant_id", "")
        if args.person and pid != args.person:
            continue
        rows = list(csv.DictReader(open(d / "events.csv")))
        on = {r["prompt"]: r for r in rows if r["event"] == "prompt_on"}
        for r in rows:
            if r["event"] != "prompt_off" or r["prompt"] not in on:
                continue
            a, b = float(on[r["prompt"]]["t"]), float(r["t"])
            sid = meta["session_id"]
            name = f"{pid.split('-')[0]}_{sid[4:8]}{sid[9:13]}_{on[r['prompt']]['label']}_{int(r['prompt']) + 1:02d}.mp4"
            if not (out / name).exists():
                run(["ffmpeg", "-y", "-ss", f"{max(0, a - args.pad):.3f}", "-i", str(d / "video.mp4"),
                     "-t", f"{b - a + 2 * args.pad:.3f}", "-vf", "scale=-2:'min(720,ih)'", "-an",
                     "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", str(out / name)])
            n += 1
        if args.full and pid == args.full:
            name = f"FULL_{pid.split('-')[0]}_{meta['session_id'][4:8]}{meta['session_id'][9:13]}.mp4"
            if not (out / name).exists():
                run(["ffmpeg", "-y", "-i", str(d / "video.mp4"), "-vf", "scale=-2:'min(720,ih)'", "-an",
                     "-c:v", "libx264", "-preset", "veryfast", "-crf", "30", str(out / name)])
    print(f"{n} gesture clips in {out}")


if __name__ == "__main__":
    main()
