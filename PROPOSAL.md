# Project requirements (from the approved proposal + instructor feedback)

This file is the source of truth for WHAT the project must deliver. Read it before
planning work. Grade received on the proposal: 20 (approved, "excellent").

## Goal
Webcam / device camera recognizes hand gestures in real time so a presenter can
control slides (proposal: next, previous, pointer, pause, zoom; current scope: next, previous, draw/highlight) without a clicker, while
IGNORING the natural hand movements people make when talking.

## Prediction task
Classify short windows of hand-landmark motion into a control command
(0 = no gesture, next, previous, pointer, pause, zoom in, zoom out) with a
confidence score. A command fires only above a threshold (see gating.py).

## Target performance
- Catch >= ~95% of intentional gestures
- < 1 false trigger per 10 minutes of normal talking (= 0.1 per minute)
- End-to-end latency < ~300 ms (gesture end -> action)
- A false slide change is worse than a missed gesture: false triggers matter more than accuracy.

## Metrics (in this order)
1. **HEADLINE: false activations per minute of natural speaking, on held-out people**
   (instructor: "keep false triggers during natural speech as the headline, measured
   on held-out people, which covers both" [false triggers + generalization]).
2. Per-gesture precision / recall / F1 on held-out users.
3. End-to-end latency in ms.
4. User-level check: task success when real people give a short scripted presentation.

## Models to compare (all three required)
| Role | Model | Status |
|---|---|---|
| Baseline | Rule-based landmark heuristics (joint angles, finger extension, swipe-distance rule) | TODO |
| Proposed | Temporal NN on landmark sequences (1D CNN / GRU / tiny transformer), "no gesture" class trained on natural talking, augmentation (rotation, scale, noise) | **Chosen** (2026-11-25): 1D CNN, 1.5 s window. IPN grouped CV macro F1 0.81-0.83 (RF 0.71, boosting 0.68-0.69, ensemble 0.72); IPN event replay 87.6% detected at 0.76 FP/min, 73.5% at <= 0.1 FP/min. See results/motion_comparison.md |
| Comparison | End-to-end video model on raw frames (small VideoMAE or X3D, fine-tuned) - tests whether pixels add anything over landmarks, and the latency cost. Needs GPU. | TODO |
| Optional | Frontier multimodal model prompted with clips (cost / latency gap) | optional |
| Draw mode (added 2026-11-26) | Rule baseline (Gesture_drawing finger rules) vs learned pose classifier (RF / MLP on landmarks) | PLANNED - DRAWING_ANALYSIS.md section 6 |

All models must be scored with the same protocol (same held-out people, same
event-level replay, same false-trigger metric).

## Gestures
PEN WORKFLOW (user decision 2026-11-27 18:18 - supersedes earlier highlight/erase shapes):
- PEN ON  = "ok" sign (thumb + index circle), held ~1 s -> enter pen mode (PowerPoint Ctrl+P pen,
  or Ctrl+I highlighter).
- WRITE   = in pen mode, index finger up ("one") -> ink follows the index fingertip (mouse button
  down + move). Uses the RULE-BASED finger-up logic from the Gesture_drawing project (index tip
  above its middle joint, other fingers down) - reimplemented, not copied (no licence).
  Any other hand shape in pen mode = pen lifted (no ink), like the original project.
- PEN OFF + ERASE = closed fist, held ~1 s -> erase all ink on the slide (PowerPoint E) and leave
  pen mode (Ctrl+A). The fist does nothing outside pen mode (fists are common while talking).
- Next / previous = sideways thumbs (unchanged). Navigation only works outside pen mode.
ML vs rules: the learned pose classifier recognises the COMMAND poses (thumb_right, thumb_left,
ok, fist, none) from HaGRID (+ rotation for thumbs); writing with the index finger stays rule-based.
Suggested improvements to keep in mind (from DRAWING_ANALYSIS.md): smooth the fingertip
(One Euro filter), map a central box of the camera image to the full screen, ~0.3 s before ink
starts so a passing index finger doesn't leave a mark.

NEXT / PREVIOUS = SIDEWAYS THUMBS (user decision 2026-11-27, latest - supersedes the
two_right / two_left index+middle version recorded earlier the same day):
- next     = fist with the thumb pointing to the presenter's OWN RIGHT  (class thumb_right)
- previous = fist with the thumb pointing to the presenter's OWN LEFT   (class thumb_left)
- Training data (user's method, HaGRID approved for these classes): take HaGRIDv2 `like`
  (thumbs up) and rotate the IMAGE 90 deg CLOCKWISE -> thumb points to image-right; take
  `dislike` (thumbs down) and rotate 90 deg CLOCKWISE -> thumb points to image-left. Rotate the
  images, then run MediaPipe on the rotated images (not just rotating landmark numbers).
  Optional: also rotate like/dislike 90 deg COUNTER-clockwise to double the data for each side.
- Labels must follow the thumb direction in the image, converted to the presenter's own side
  consistently with live use: in the RAW (un-flipped) webcam image the person's own right =
  image LEFT. Never decide left/right from pose_features (it mirrors left hands).
  CHECKED 2026-11-27: the HaGRID sample MIXES mirrored and un-mirrored photos (a shop sign reads
  backwards in one, a "Superdry" T-shirt reads correctly in another), and leading_hand /
  MediaPipe handedness can't settle it. It doesn't matter: labels use the thumb direction IN THE
  IMAGE. FINAL MAPPING: like rotated 90 cw -> thumb to image right -> thumb_left = PREVIOUS;
  dislike rotated 90 cw -> thumb to image left -> thumb_right = NEXT (extract_hagrid_pose.py).
- Recommended structure: ML classifier recognises "sideways thumb" (vs none / other shapes);
  direction from the thumb vector angle (base -> tip), within ~+/-35 deg of horizontal.
  Rotation jitter ~+/-20-30 deg around the target, so up / down / sideways stay separable.
  Un-rotated thumbs up / down count as NONE (people do them while talking).
- Test on REAL sideways thumbs from our own recordings (synthetic-rotation train vs real test is
  a report point). Recorder prompts for next / previous must change to sideways thumbs.
- Highlight / erase: see PEN WORKFLOW above.
NO TRAINING until the user says so.

GESTURE SET (user decision 2026-11-27, supersedes the swipe + draw-mode plans): NO MOTION
DETECTION in the app. Four commands, each a held hand shape (fires once per hold, hold_s):
- next     = fist with index + middle finger out, pointing to the person's OWN right (pose class two_right)
- previous = same shape pointing to their own left (two_left)
- highlight = index finger pointing (class point), traced over the slide: continuous mode, NOT BUILT
  (plan: Ctrl+I + mouse drag following the index fingertip, DRAWING_ANALYSIS.md section 3)
- erase    = fist held (class fist) -> PowerPoint E (erase all ink)
Zoom, pause, pointer, play, swipes/throws are REMOVED from the app. gating.GateConfig.motion_actions
is empty by default; the 1D CNN (models/motion.joblib) stays only for the model comparison and
its tools (evaluate_ipn_events.py, webcam_motion_test.py) pass gating.SWIPE_ACTIONS.
Left/right must be decided from RAW image-space landmarks (un-flipped camera: the person's own
right = image LEFT), never from pose_features, which mirrors left hands.
NO TRAINING until the user says so. No pose model exists yet, so controller.py fires nothing.
Pose data options: own recordings (record_own.py prompts all four) and/or a HaGRID subset
(per-class zips: fist, one/point, two_up, no_gesture - needs the user's OK; HaGRID has no
sideways class, so direction would come from landmark geometry + rotation augmentation).
NOTE for the report: the proposal's 'temporal NN on landmark sequences' is no longer used by the
app; the IPN CNN comparison remains as an experiment.

SCOPE UPDATE (user decision 2026-11-26) - supersedes the 2026-11-25 scope: final app = swipe right / swipe left (next / previous slide, trained 1D CNN) + DRAW / HIGHLIGHT on slides (rule-based mode inspired by the Gesture_drawing project). Zoom in / zoom out REMOVED as actions (the CNN's zoom classes stay as extra 'not a swipe' classes, mapped to no action - no retraining). Pointer and pause remain out of scope. Implementation is planned for later: read DRAWING_ANALYSIS.md first.

SCOPE (user decision 2026-11-25): only FOUR commands - next slide, previous slide, zoom in, zoom out (motion model: IPN throw left/right + zoom in/out). Pointer and pause are OUT OF SCOPE for now; do not build them unless the user asks. Mention the scope change from the proposal in the final report.

HaGRID DROPPED for now (user decision 2026-11-25): no pose model is trained. The open-palm pose gate is not used (IPN swipes are grab-then-flick, so it would block real swipes). extract_hagrid.py is kept but unused.

| Command | Gesture (held) | Current status |
|---|---|---|
| Next slide | Thumb pointing to your own right (sideways thumb) | Data: HaGRID `dislike` rotated 90 deg clockwise (thumb -> image left = your right); dataset built by extract_hagrid_pose.py; recorder prompts it (2026-11-27); gate still uses the old two_right shape - update; no pose model yet |
| Previous slide | Thumb pointing to your own left | Data: HaGRID `like` rotated 90 deg clockwise (thumb -> image right = your left); dataset built by extract_hagrid_pose.py; recorder prompts it (2026-11-27); gate still uses the old two_left shape - update; no pose model yet |
| Pen on | "ok" sign held ~1 s | Data: HaGRID `ok`; not built |
| Write | Index finger up, in pen mode | Rule-based (Gesture_drawing logic); not built |
| Pen off + erase all | Fist held ~1 s, only in pen mode | Data: HaGRID `fist`; gate maps fist -> E (must become pen-mode only); no pose model yet |
| Swipes, zoom, pause, pointer, play | - | REMOVED from the app 2026-11-27 (IPN CNN kept as an experiment) |

## Data
### Training / validation
- Public: IPN Hand (dynamic; replaced Jester). HaGRID (static shapes) DROPPED for now. Pretrained
  MediaPipe hand landmarker as a FIXED component (instructor: this is fine).
- Team-recorded: clips of each gesture from ~10-15 people, varied lighting/angles,
  PLUS hours of "negative" footage of people talking naturally with their hands.
- Validation split BY PERSON, never by clip.
- Report two training setups: (a) public data only, (b) public + our training recordings.

### Test set (never used for training or tuning)
- Recorded by us, not from any existing benchmark (requirement: "test data is not
  derived from a previously existing ML dataset").
- 20+ volunteers NOT in the training data.
- 3-5 minute mock presentations on their own topics.
- Vary rooms, lighting, camera position (laptop, tripod, phone), clothing (sleeves,
  jackets, glasses).
- Each presenter performs a scripted set of gestures at known moments mixed into
  natural talk; ground truth = script timestamps + manual check on video.
- Hold out some PEOPLE and some ROOMS entirely.
- Freeze all models, thresholds and gating settings before running the test set.

## Ethics / consent
- Get WRITTEN consent from every volunteer (instructor recommendation).
- No IRB needed as long as we don't publish; check IRB if we decide to publish.

## Instructor warnings
- Recording 10-15 training people + 20+ test people is a large effort: START EARLY.
- Fine-tuning a video model requires a GPU; the landmark models do not.

## Plan (user decision 2026-11-25)
- KEEP the existing landmark-model comparison (RF, MLP, LightGBM, HGB, ensemble, 1D CNN) in
  results/motion_comparison.md as supporting evidence for choosing the CNN.
- NEXT: build (1) the rule-based baseline and (3) the video model, then score both with the
  same protocol as the CNN (grouped 5-fold CV by subject on IPN, evaluate_ipn_events.py replay,
  FP/min, per-gesture recall, wrong-action %, latency). Scope (2026-11-27): next, previous, highlight, erase.

## Open gaps / TODO (keep updated)
- [x] Recording tool with on-screen scripted prompts that logs gesture timestamps automatically (record_own.py: scripted + natural-talk modes, per-session participant/room/camera/lighting, refuses people/rooms in both splits)
- [x] Written consent form (editable doc, printable; fill in course, deletion dates, contact before printing)
- [ ] Natural-talking negative footage (training people only) added to the "none" class
- [-] Pointer + pause: out of scope for now (user decision)
- [x] Recorder v2 prompts the final gesture set (thumb right = next, thumb left = previous, ok = pen on, index = write, fist = pen off + erase), saves to recordings/<split>/ - 2026-11-27
- [ ] Record training people (scripted + natural talk) and test people (20+, other rooms)
- [ ] Update gating.static_actions + controller.py to thumb_right / thumb_left / ok / fist + pen mode
- [ ] Pen mode in controller.py (ok = pen on, index = write, fist = off + erase; ink colour RED via SlideShowView.PointerColor; see DRAWING_ANALYSIS.md)
- [ ] Pose model or rules for two_right / two_left / point / fist / none (no training until the user says so)
- [x] HaGRID pose dataset built (500k/384p sample -> data/hagrid_pose.npz: thumb_left/right from rotated like/dislike, ok, fist, none; 91% MediaPipe detection) - 2026-11-27, awaiting user review
- [ ] Train the pose classifier (5-fold CV grouped by user_id) - only after the user confirms the dataset
- [ ] Re-run evaluate_ipn_events.py with zoom actions disabled (swipe-only numbers)
- [ ] Drawing metrics: false draw-mode entries per minute of natural talk; stroke-accuracy trace test
- [ ] Highlight/erase pose classifier vs rule baseline (classes point / fist / none; accuracy by hand angle) - not before the user allows training
- [x] Event-level evaluation (evaluate_ipn_events.py: out-of-fold replay through the gate, threshold/confirm sweep)
- [ ] Rule-based baseline (score it with evaluate_ipn_events.py)
- [ ] Video model (VideoMAE / X3D) comparison on GPU, incl. latency
- [ ] Latency measurement in the event replay and live (CNN inference: ~3.5 ms per frame on CPU)
- [ ] Freeze the motion operating point: PROVISIONAL 0.7/0.10 (2026-11-25, in models/motion.joblib); revisit with own natural-talking footage from training people
- [ ] Test-set recording + evaluation script (frozen pipeline, per-person and per-room results)
- [ ] Optional arm/disarm gesture if false triggers stay above 0.1/min
