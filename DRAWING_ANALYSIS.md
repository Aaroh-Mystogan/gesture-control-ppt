> **UPDATE 2026-11-27:** the final pen workflow is: ok sign = pen on, index finger = write
> (rule-based, this project's logic), fist = pen off + erase all. It supersedes the state machine
> in section 4 and the pose classes in section 6. See PROPOSAL.md.

# Analysis: Gesture_drawing (Suhani Patel) and how to use it in our project

Studied 2026-11-26. Source: Gesture_drawing-main.zip (app.py, 1,127 lines; README; MediaPipe
hand_landmarker.task - the same model we use). **No code from it is in our repo yet.**

## UPDATE 2026-11-27 (user decision, supersedes section 6 classes)
Gesture set = next / previous (**held** fist with index + middle pointing right / left - no
swipes, no motion model in the app), **highlight** (index finger points and traces) and **erase**
(fist held -> E). No enter/exit/pen-up gestures; no training for now. Sections 3 and 6 still
describe how highlighting and a later pose classifier would work (classes: point / fist / none).

## Decided scope (2026-11-26)
Final app = **swipe right / swipe left (next / previous slide) + draw / highlight on slides.**
Zoom in / zoom out removed.

---

## 1. How the project works

**It is 100% rule-based - no machine learning** beyond MediaPipe's hand tracker.

Per frame (mirrored webcam, 1280x720, MediaPipe VIDEO mode, 1 hand, confidence 0.65):
1. **Finger up/down** (`finger_states`): a finger is "up" if its tip is above its middle joint
   (index: landmark 8.y < 6.y; middle 12 < 10; ring 16 < 14; pinky 20 < 18). Thumb: tip vs IP
   joint on the x-axis, flipped by handedness.
2. **Finger pattern -> gesture** (`gesture_from_fingers`): 11 of the 32 up/down combinations
   are mapped; everything else = NONE.
3. **Mode logic** in one big `main()` loop: free mode vs assist mode, colour picker, shape menu.
4. **Drawing**: while the gesture is DRAW (index only), draw a line from the previous index-tip
   position to the current one onto a transparent RGBA canvas (6 px), blended over the camera image.

| Gesture | Free mode action |
|---|---|
| Index only | Draw |
| Index + thumb | Erase (28 px transparent line) |
| All five fingers (open palm) | **Clear canvas - instantly, on one frame** |
| Index + middle + ring | Open colour picker (hold 2 s on a colour to lock it) |
| Middle + ring + pinky / thumb + pinky | Assist (shapes) mode on / off |
| Pinky, finger counts, pinch... | Shape menu, drag, resize, rotate (assist mode) |

About 80% of the code is shapes, the colour picker and UI. **The part we need is ~100 lines:**
`finger_states`, the DRAW / ERASE / CLEAR branches, the RGBA canvas and line drawing.

## 2. Why it "works well" - and why that won't carry over as-is

It works for its setting: **one person sitting close to a laptop webcam, deliberately drawing,
not talking.** A presenter is a different situation, and our proposal's headline metric is
false triggers during natural speech.

| Issue in the original | Effect for a presenter | What we need |
|---|---|---|
| Every gesture fires on a **single frame** - no hold time, no confirmation | A raised index finger while talking = an instant stroke on the slide | Explicit DRAW mode, entered by a held gesture (~1 s); hold times on all commands |
| **Open palm = clear everything, instantly** | Open palms are the most common talking gesture - ink would vanish constantly | Erase-all only inside draw mode and only after a long hold (~1.5 s), or drop it |
| No pen-up / hover state: index up = ink | Can't move to a new spot without drawing a line | Pen down = index only; pen up = index + middle (move without drawing) |
| Finger up = "tip above middle joint" on the y-axis | Fails when the hand is tilted, sideways or pointing down (common when standing) | Use joint angles / distance from the wrist instead (orientation-independent) |
| Thumb test uses x-axis + handedness | Unreliable for many hand rotations | Same: angle-based test, or ignore the thumb |
| **No smoothing on strokes** (EMA used only for the colour-picker cursor) | Jittery lines, especially at a distance | Smoothing filter (e.g. One Euro filter) on the index tip |
| Draws on the **camera window**, not on the slides | Useless during a real presentation | Draw on the PowerPoint slide itself (section 3) |
| Whole camera frame maps to the canvas | Hard to reach slide edges, arm gets tired | Map a central "active box" of the camera image to the full screen |
| No interaction with swipes | Moving the index while drawing could fire next/previous | Suspend swipe detection while in draw mode |

## 3. How drawing should work in our app

**Recommended: use PowerPoint's own ink tools and drive the mouse.** In Slide Show mode
PowerPoint has built-in pen and highlighter tools with keyboard shortcuts (check on your
version): Ctrl+P = pen, Ctrl+I = highlighter, Ctrl+A = back to arrow, E = erase all ink on the
slide. Our app would:
1. Enter draw mode -> send Ctrl+P (pen) or Ctrl+I (highlighter).
2. Map the smoothed index-fingertip position to screen coordinates; pen down = mouse button
   down (pyautogui `mouseDown` / `moveTo` / `mouseUp`), pen up = button released.
3. Exit draw mode -> Ctrl+A.

Advantages: ink appears on the real slide, PowerPoint handles rendering and can keep the
annotations, no extra window. Alternative (more work, only if needed): a transparent always-on-top
overlay window that we draw into ourselves.

## 4. Proposed state machine (to implement later)

```
PRESENT mode (default)                       DRAW mode
  CNN swipe detection ON                       swipe detection OFF
  swipe right/left -> next/previous            index only        -> pen down (draw)
  hold "enter draw" gesture ~1 s  ----------->  index + middle    -> pen up (move cursor)
                                 <-----------   hold "exit" gesture ~1 s (e.g. fist)
                                                hold open palm ~1.5 s -> erase all ink (E)
                                                toggle gesture    -> pen <-> highlighter
```
The "enter draw" gesture must be something people rarely do while talking (e.g. index + pinky
held up), and the hold time is what keeps false entries down.

## 5. What this means for the ML side and the report
- **Swipes stay on the trained 1D CNN.** No retraining needed: the model's zoom classes can
  stay as extra "not a swipe" classes and are simply mapped to no action. Re-run
  `evaluate_ipn_events.py` with zoom actions disabled to get swipe-only numbers.
- **Draw mode gets its own ML component** (decided 2026-11-26, see section 6): a learned hand-pose
  classifier compared against the original project's rules. The line drawing itself stays geometry.
  (The required rule-based *baseline* for swipes vs the CNN is still needed separately.)
- **New metrics for drawing**: false draw-mode entries per minute of natural talking (same idea
  as the headline metric), and a stroke-accuracy test (trace a shape on a slide; measure
  deviation and time).
- **Report**: credit the original project (Suhani Patel, Gesture_drawing) as the source of the
  finger-state drawing idea, and describe what we changed for presenters (section 2). The repo
  has **no licence file**, so by default the code is not licensed for reuse: reimplement the
  generic logic ourselves rather than copying code, and cite it.

---

## 6. DECIDED (2026-11-26): ML for draw mode = learned pose classifier vs rule baseline

The drawing itself (joining fingertip positions into a line) stays geometry. The DECISIONS in draw
mode become an ML classification problem, compared against the original project's rules.

### Classes (one frame of landmarks -> one label)
| Class | Hand shape | Used for |
|---|---|---|
| `pen_down` | index finger only | draw / highlight |
| `pen_up` | index + middle | move the cursor without drawing |
| `enter` | index + pinky ("rock") | hold ~1 s in PRESENT mode -> enter DRAW mode |
| `exit` | fist | hold ~1 s in DRAW mode -> back to PRESENT mode |
| `none` | anything else, incl. natural talking hands | no action |
(Exact shapes can change after a quick usability check; keep the class list in one place in code.)

### Models to compare (same held-out people, same metrics)
1. **Rule baseline** = reimplementation of Gesture_drawing's finger-up/down logic
   (tip above middle joint; thumb by x + handedness), mapped onto the classes above.
   Write our own implementation from the description; do not copy app.py (no licence).
2. **Learned classifier** on landmarks: reuse `features.pose_features` (wrist-centred, hand-length
   scale, left hands mirrored). Try RF and a small MLP. Use `augment_pose` with LARGER rotations
   (about +/-45 degrees) so tilted / sideways hands are covered - this is exactly where rules fail.
3. Live use: the predicted pose must be stable for ~100 ms before pen down / pen up changes
   (same idea as the swipe confirmation), and enter / exit need the ~1 s hold.

### Data
- **Default: our own recordings.** Add a `poses` session type to `record_own.py`: on-screen
  prompts for each class (~10 s each), asking the person to vary hand angle, distance and
  left/right hand; plus the natural-talking footage already planned (-> `none`). Labels come from
  the prompt timestamps. Training people and test people stay separate, as for swipes.
- **Optional, needs the user's OK** (HaGRID was dropped on 2026-11-25): a small HaGRID subset
  with only the matching classes - `one` (pen_down), `peace` (pen_up), `rock` (enter), `fist`
  (exit), `no_gesture` (none). `extract_hagrid.py` already exists. Would allow "public-only vs
  public + ours" for poses too.

### Evaluation (report)
- Per-class precision / recall / F1, rules vs classifier, on held-out people.
- **Accuracy by hand angle** (bin the wrist -> middle-knuckle angle: upright / tilted / sideways)
  - expected to show rules collapsing on tilted hands.
- **Accidental draw-mode entries and accidental strokes per minute of natural talking**
  (same idea as the headline metric).
- Stroke-accuracy trace test in PowerPoint (trace a shape; deviation + time), rules vs classifier.
