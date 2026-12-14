"""Live demo: show what each gesture WOULD do, on a simulated slide. Sends no keys.

  python gesture_demo.py                 # webcam
  python gesture_demo.py --camera 1      # another camera
  python gesture_demo.py --video recordings/<session>/video.mp4 --save demo.mp4   # replay a recording

Left: your camera (mirrored, no landmark overlay), what the system sees, and the hold progress.
Right: a stand-in slide. Next / previous change the slide, OK sign (hold 2 s) turns the pen on,
the index finger up writes red ink, a fist (hold 2 s, pen mode) turns the pen off and erases the ink.
Keys: q = quit, r = reset the slides and ink.

Same rules and hold logic as evaluate_own.py (final_gestures.py). No model is used or trained.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from final_gestures import GestureLogic, LogicConfig, Rules, classify
from landmarker import DEFAULT_MODEL, HandTracker

W, H = 1280, 640
CAM = (24, 56, 424, 281)            # x, y, w, h of the camera view
SLIDE = (472, 56, 784, 441)         # x, y, w, h of the slide (16:9)
BG, PANEL, INK_RED, INK_TEXT = (34, 30, 28), (52, 47, 44), (30, 30, 235), (110, 110, 255)
WHITE, GREY, GREEN, AMBER, BLUE = (245, 245, 245), (160, 155, 150), (110, 200, 90), (60, 180, 245), (235, 160, 70)

SLIDES = [("Welcome", "Gesture-controlled slides"), ("The problem", "Clickers get lost, remotes need hands"),
          ("Our approach", "A webcam and hand shapes"), ("Results", "Fewer than 0.1 false triggers per minute"),
          ("Demo", "Try the gestures on this slide"), ("Thank you", "Questions?")]

SHAPE_TEXT = {
    "none": "no gesture", "fist": "fist", "next": "thumb to your RIGHT",
    "prev": "thumb to your LEFT", "ok": "OK sign", "write": "index finger up",
}
ACTION_TEXT = {"next": "NEXT SLIDE", "prev": "PREVIOUS SLIDE", "pen_on": "PEN ON",
               "pen_off_erase": "PEN OFF + ERASE ALL"}


def text(img, s, x, y, scale=0.6, color=WHITE, thick=1):
    cv2.putText(img, s, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


class Demo:
    def __init__(self):
        self.logic = GestureLogic(LogicConfig())
        self.slide = 0
        self.ink = {i: [] for i in range(len(SLIDES))}     # slide -> list of strokes (lists of points)
        self.stroke = None
        self.tip = None                                    # smoothed fingertip in slide coords
        self.flash, self.flash_t = "", -1e9
        self.log = []                                      # (t, text)

    def reset(self):
        self.__init__()

    def step(self, t, label, tip_norm):
        """label: per-frame hand shape ('none' if no hand); tip_norm: index fingertip (x, y) 0..1."""
        r = self.logic.update(t, label)
        a = r["action"]
        if a == "next":
            if self.slide < len(SLIDES) - 1:
                self.slide += 1
            self.flash = ACTION_TEXT[a]
        elif a == "prev":
            if self.slide > 0:
                self.slide -= 1
            self.flash = ACTION_TEXT[a]
        elif a == "pen_on":
            self.flash = ACTION_TEXT[a]
        elif a == "pen_off_erase":
            self.ink[self.slide] = []
            self.stroke = None
            self.flash = ACTION_TEXT[a]
        if a:
            self.flash_t = t
            self.log.append((t, ACTION_TEXT[a]))
        if r["writing"] and tip_norm is not None:
            # mirrored like the preview; use the middle of the frame so the edges are reachable
            sx = (1 - np.clip((tip_norm[0] - 0.15) / 0.70, 0, 1)) * SLIDE[2]
            sy = np.clip((tip_norm[1] - 0.05) / 0.65, 0, 1) * SLIDE[3]
            p = np.array([sx, sy], dtype=np.float32)
            self.tip = p if self.tip is None else 0.6 * self.tip + 0.4 * p
            if self.stroke is None:
                self.stroke = []
                self.ink[self.slide].append(self.stroke)
            self.stroke.append((int(self.tip[0]), int(self.tip[1])))
        else:
            self.stroke, self.tip = None, None
        return r

    def draw(self, frame_bgr, t, raw_label, r, have_hand):
        img = np.full((H, W, 3), BG, np.uint8)
        text(img, "Gesture control demo", 24, 34, 0.9, WHITE, 2)
        text(img, "nothing is sent to PowerPoint", 330, 34, 0.55, GREY)

        # camera (mirrored, no landmarks)
        x, y, w, h = CAM
        cam = cv2.resize(cv2.flip(frame_bgr, 1), (w, h))
        img[y:y + h, x:x + w] = cam
        cv2.rectangle(img, (x, y), (x + w, y + h), GREY, 1)

        # status panel
        py = y + h + 16
        cv2.rectangle(img, (x, py), (x + w, py + 250), PANEL, -1)
        text(img, "Seen now", x + 14, py + 28, 0.55, GREY)
        seen = SHAPE_TEXT.get(raw_label, raw_label) if have_hand else "no hand"
        text(img, seen, x + 14, py + 58, 0.9, GREEN if r["shape"] != "none" else WHITE, 2)
        text(img, "Hold to trigger", x + 14, py + 94, 0.55, GREY)
        cv2.rectangle(img, (x + 14, py + 104), (x + w - 14, py + 124), BG, -1)
        if r["progress"] > 0:
            cv2.rectangle(img, (x + 14, py + 104), (x + 14 + int((w - 28) * r["progress"]), py + 124), AMBER, -1)
        need = {"next": "NEXT", "prev": "PREVIOUS", "ok": "PEN ON", "fist": "PEN OFF + ERASE", "write": "WRITING"}
        text(img, need.get(r["shape"], "-"), x + 14, py + 148, 0.55, WHITE)
        text(img, "Pen mode", x + 14, py + 184, 0.55, GREY)
        text(img, "ON  (index finger writes, fist erases)" if r["pen"] else "OFF  (OK sign, hold 2 s, turns it on)",
             x + 14, py + 210, 0.55, INK_TEXT if r["pen"] else WHITE, 2 if r["pen"] else 1)
        last = self.log[-1][1] if self.log else "-"
        text(img, "Last action: " + last, x + 14, py + 238, 0.55, WHITE)

        # slide
        sx, sy, sw, sh = SLIDE
        slide = np.full((sh, sw, 3), 255, np.uint8)
        title, sub = SLIDES[self.slide]
        cv2.rectangle(slide, (0, 0), (sw, 70), BLUE, -1)
        text(slide, f"{self.slide + 1}. {title}", 24, 46, 1.1, WHITE, 2)
        text(slide, sub, 40, 150, 0.9, (60, 60, 60), 2)
        for i in range(3):
            cv2.rectangle(slide, (40, 190 + i * 56), (40 + 140 + i * 90, 226 + i * 56), (225, 225, 225), -1)
        for stroke in self.ink[self.slide]:
            if len(stroke) > 1:
                cv2.polylines(slide, [np.array(stroke, np.int32)], False, INK_RED, 4, cv2.LINE_AA)
        if self.tip is not None:
            cv2.circle(slide, (int(self.tip[0]), int(self.tip[1])), 7, INK_RED, -1, cv2.LINE_AA)
        if t - self.flash_t < 1.2 and self.flash:
            cv2.rectangle(slide, (0, sh - 70), (sw, sh), (40, 40, 40), -1)
            text(slide, self.flash, sw // 2 - 12 * len(self.flash), sh - 24, 1.1, AMBER, 3)
        img[sy:sy + sh, sx:sx + sw] = slide
        cv2.rectangle(img, (sx, sy), (sx + sw, sy + sh), GREY, 1)
        text(img, f"Slide {self.slide + 1} of {len(SLIDES)}", sx + sw - 110, sy - 12, 0.6, GREY)

        # legend
        ly = sy + sh + 40
        items = ["NEXT: thumb sideways to your right", "PREVIOUS: thumb sideways to your left",
                 "PEN ON: OK sign, hold 2 s", "WRITE: index finger up", "PEN OFF + ERASE: fist, hold 2 s"]
        for i, s in enumerate(items):
            text(img, s, sx + (i % 2) * 400, ly + (i // 2) * 28, 0.52, GREY)
        text(img, "q = quit   r = reset", 24, H - 16, 0.5, GREY)
        return img


def open_capture(args):
    if args.video:
        return cv2.VideoCapture(args.video)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", help="replay a recording instead of the webcam")
    ap.add_argument("--save", help="also write the demo screen to this mp4")
    ap.add_argument("--no-window", action="store_true", help="no window (with --video --save)")
    ap.add_argument("--hand-model", default=str(DEFAULT_MODEL))
    args = ap.parse_args()

    cap = open_capture(args)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {'video ' + args.video if args.video else 'camera ' + str(args.camera)}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer = None
    if args.save:
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    demo, rules = Demo(), Rules()
    t0, last_ms, n = time.monotonic(), -1, 0
    with HandTracker(args.hand_model, mode="video") as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = (n / fps) if args.video else (time.monotonic() - t0)
            n += 1
            ms = max(int(t * 1000), last_ms + 1)
            last_ms = ms
            h, w = frame.shape[:2]
            det = tracker.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), ms)   # UN-mirrored frame
            label, tip = "none", None
            if det is not None:
                lms, _ = det
                label = classify(lms, w, h, rules)
                tip = (float(lms[8, 0]), float(lms[8, 1]))
            r = demo.step(t, label, tip)
            img = demo.draw(frame, t, label, r, det is not None)
            if writer is not None:
                writer.write(img)
            if not args.no_window:
                cv2.imshow("gesture demo (q to quit, r to reset)", img)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("r"):
                    demo.reset()
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
