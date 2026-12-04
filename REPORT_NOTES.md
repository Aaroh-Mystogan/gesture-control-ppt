# Report notes: project history, decisions and results

Raw material for the final report. Every number below comes from a log or result file in
this repo (source in brackets). **Keep appending** as new work is done: add the date,
what changed, why, and the numbers. Do not rewrite history; corrections go in as new entries.

---

## 1. Timeline at a glance

| # | Stage | Key result |
|---|---|---|
| 1 | Proposal approved (grade 20, "excellent") | Headline metric = false triggers during natural speech on held-out people |
| 2 | Pipeline design: MediaPipe landmarks -> features -> classifier -> gating | Landmarks only, never pixels (for the proposed model) |
| 3 | Dataset choice: Jester -> **IPN Hand** | Smaller, 30 fps, open licence, continuous video with natural non-gestures |
| 4 | Landmark extraction on all 200 IPN videos (parallel) | 800,489 frames, hand detected in 80.5% |
| 5 | v2 features (wrist + thumb-index pinch), RF | CV macro F1 **0.557** |
| 6 | Looked at the actual IPN gestures (debug clips) | "Throw" = grab-then-flick; zoom = 3-finger spread; median gesture ~1.9 s |
| 7 | v3 full-landmark features, RF / MLP | CV macro F1 **0.70-0.71** |
| 8 | Window length test (1 / 1.5 / 2 s) | **1.5 s** best |
| 9 | Event-level replay evaluation built | Real-use metric: % gestures caught + false triggers/min |
| 10 | Live webcam test exposed gating problems | Too-strict settings; return stroke fired opposite action |
| 11 | Gating fixes + mirror augmentation + boosting + ensemble | Small gains (0.68-0.72) |
| 12 | **1D CNN on landmark sequences** | CV macro F1 **0.81-0.83**; 87-88% gestures caught |
| 13 | Scope decisions | HaGRID dropped; scope = next, previous, zoom in, zoom out |

---

## 2. Design decisions and why

- **MediaPipe HandLandmarker as a fixed front end** (approved by instructor). Removes skin
  tone, background and lighting from the problem; 21 3-D keypoints per hand per frame.
- **We run MediaPipe ourselves on public data** instead of using dataset-provided landmarks, so
  training and test features come from the exact same extractor.
- **Features in seconds and hand-lengths**, resampled to 12 Hz -> independent of camera frame
  rate (12 fps Jester / 30 fps IPN / any webcam) and of distance to the camera.
- **Motion uses raw image direction** (no mirroring of live frames); pose features (unused now)
  mirrored left hands.
- **Dataset: Jester -> IPN Hand.** Jester: 22.8 GB, Qualcomm account, research-only, 12 fps,
  one clip per label. IPN Hand: 4.6 GB, CC BY 4.0, no account, 640x480 @ 30 fps (matches a webcam),
  continuous videos with natural non-gesture movement between gestures. IPN classes used:
  G05/G06 throw left/right -> previous/next swipe; G10/G11 zoom in/out; D0X non-gesture -> none;
  all other IPN gestures (pointing, clicks, throw up/down, open twice...) -> "none" as hard negatives.
- **All 200 IPN videos used for training; our own recordings are the only test set.** Model and
  threshold choices made with **5-fold cross-validation grouped by person** (50 people; the official
  IPN train/test lists have 37 / 13 people with zero overlap) so no person is in both sides of a fold.
- **Parallel extraction.** Machine: 28 logical cores but only ~3 GB RAM free, so 10 shards
  (~180 MB each). Verified sharded output is **byte-identical** to single-process output.
- **Cached full landmark tracks** (data/ipn_tracks/) so feature experiments no longer re-run
  MediaPipe; rebuilding from cache reproduced the v2 dataset exactly (reproduction check PASSED).
- **GPU**: not needed for landmark models (training takes seconds-minutes on CPU; MediaPipe Python
  has no Windows GPU support). Used for CNN training; needed for the video model.

---

## 3. Data statistics (IPN Hand, all 200 videos)

[logs/build_w1.log, check_v2.log]
- 200 videos, 50 people, 800,489 frames; MediaPipe found a hand in **80.5%** of frames.
- Annotated segments with a usable window: swipe_left 199/200, swipe_right 200/200,
  zoom_in 199/200, zoom_out 198/200, non-gesture 709/1431, other gestures (hard negatives) 3400/3418.
- 1.0 s windows: 7,738 samples (none 5,378; ~590 per gesture). 1.5 s windows: 7,197 samples
  (none 4,865; ~580 per gesture). Class imbalance ~8-9 : 1 none vs each gesture.

---

## 4. Results: landmark models (all IPN, grouped 5-fold CV by person)

### 4a. Per-window macro F1 across iterations
[logs/train_*.log, cv_*.log]

| Iteration | Features | Window | Model | CV macro F1 |
|---|---|---|---|---|
| First model | v2: wrist position + thumb-index pinch | 1.0 s | RF | 0.557 |
| Richer features | v3: full-landmark motion features | 1.0 s | RF | 0.696 |
| | v3 | 1.0 s | MLP | 0.705 |
| | v3 | 1.0 s | MLP, class cap 1500 | 0.670 |
| Window test | v3 | 1.5 s | RF | **0.711** |
| | v3 | 1.5 s | MLP | 0.690 |
| | v3 | 2.0 s | RF | 0.674 |
| | v3 | 2.0 s | MLP | 0.641 |
| Augmentation | v3 + mirror (swap L/R labels) | 1.5 s | RF | 0.712 |
| | v3 + mirror | 1.5 s | MLP | 0.696 |
| Other algorithms | v3 | 1.5 s | HistGradientBoosting | 0.683 |
| | v3 | 1.5 s | LightGBM | 0.694 |
| | v3 | 1.5 s | Ensemble RF+MLP+LightGBM | 0.716 |
| **Sequence model** | raw landmark sequence | 1.5 s | **1D CNN** | **0.813 / 0.828 / 0.822** (seed 0 / seed 1 / final) |

Per-class F1, first model vs CNN: swipe_left 0.37 -> 0.80, swipe_right 0.51 -> 0.83,
zoom_in 0.54 -> 0.74, zoom_out 0.50 -> 0.76, none 0.87 -> 0.94.

**Takeaways:** (1) the first features were too thin - IPN "throw" is mostly a hand/finger flick,
not wrist travel; (2) once features were fixed, swapping classical algorithms (RF, boosting,
ensembles) changed little (0.68-0.72): the bottleneck was hand-designed features, not the
classifier; (3) a sequence model that learns its own temporal features gave the largest jump (+0.10).

### 4b. Event-level replay (real-use metric)
[results/motion_comparison.md; evaluate_ipn_events.py]
Each IPN video replayed frame by frame through the controller gating, each person scored by a
model that never saw them. Operating point per row = best detection with <= 1 false trigger/min
during non-gesture time.

| Setting | CV F1 | thr / confirm | Detected | Wrong action | FP/min non-gesture | FP/min other gestures |
|---|---|---|---|---|---|---|
| RF 1.5 s (no opposite block) | 0.711 | 0.5 / 0.10 | 75.8% | 17.5% | 0.79 | 2.04 |
| + opposite-action block | 0.711 | 0.5 / 0.10 | 74.8% | 16.9% | 0.76 | 2.02 |
| + mirror augmentation | 0.712 | 0.3 / 0.25 | 76.1% | 19.4% | 0.88 | 2.13 |
| HistGradientBoosting | 0.683 | 0.7 / 0.00 | 80.8% | 24.2% | 0.94 | 1.42 |
| LightGBM | 0.694 | 0.6 / 0.00 | 82.0% | 24.1% | 0.86 | 1.33 |
| Ensemble RF+MLP+LGBM | 0.716 | 0.6 / 0.00 | 81.4% | 20.4% | 0.68 | 1.10 |
| **1D CNN** | **0.813** | 0.6 / 0.10 | **87.6%** | **12.8%** | 0.76 | 0.76 |

Window length at event level (RF, thr 0.5 / confirm 0.10): 1.5 s detected 75.8% vs 2.0 s 58.6%.
MLP 1.5 s: 81.5% detected but 2.64 FP/min (too many false triggers).

### 4c. CNN trade-off: catching gestures vs false triggers
| Max FP/min allowed | thr / confirm | Detected | Wrong | FP/min non-gesture |
|---|---|---|---|---|
| 1.0 | 0.6 / 0.10 | 87.6% | 12.8% | 0.76 |
| 0.5 | **0.7 / 0.10 (provisional choice)** | 87.0% | 10.0% | 0.45 |
| 0.25 | 0.8 / 0.15 | 81.1% | 5.1% | 0.23 |
| 0.1 (proposal target) | 0.9 / 0.15 | 73.5% | 2.5% | 0.09 |

RF at the 0.1/min limit detects only 49.5%. CNN inference: ~3.5 ms per frame on CPU (latency budget 300 ms).
**Caveat:** IPN "non-gesture" is people idling at a laptop, not natural speech - the headline
metric must be measured on our own recordings.

---

## 5. Problems found and how we fixed them

| Problem | How we found it | Fix |
|---|---|---|
| 12 fps (Jester) vs 30 fps webcam mismatch | Design review | Features defined in seconds, resampled to 12 Hz |
| Jester too large / account-gated | Download attempt | Switched to IPN Hand |
| Extraction would take hours | Time estimate from 3-video test | 10 parallel shards, byte-identical output verified |
| Model predicted "none" for most gestures (F1 0.56) | Confusion matrix | Looked at clips -> full-landmark features (F1 0.70) |
| Gestures ~1.9 s long vs 1 s window | Debug clips, annotation stats | Tested 1/1.5/2 s windows -> 1.5 s |
| Live test felt very bad | Guided webcam session (threshold 0.8, confirm 0.25) | Event replay showed that setting catches only ~20% -> choose operating point from replay |
| Return stroke fired the opposite action (zoom out then zoom in) | Live test | Opposite-action block for 1.5 s after any action |
| Random 2-frame flicker could trigger zoom | Unit test | Confirmation defined in seconds (0.15 s) instead of frames |
| Classical models plateaued at ~0.70 | Algorithm comparison | 1D CNN on raw landmark sequences (0.82) |

---

## 6. Scope changes vs the proposal (explain in the report)
- **Jester -> IPN Hand** (reasons in section 2).
- **HaGRID dropped**: it would only add pointer/pause; an open-palm gate would block IPN-style swipes.
- **Pointer and pause removed** (2026-11-25).
- **Zoom removed, drawing added** (2026-11-26): final scope = swipe next / previous + draw/highlight on slides.
- **Training on all IPN data** with grouped CV instead of a fixed public validation split, because
  our own recordings are the test set.

---

## 7. Still to do (fill in results here as they come)
- [ ] Rule-based baseline - required (assignment 4c). Score with evaluate_ipn_events.py.
- [ ] Video model (VideoMAE / X3D, GPU) - promised in proposal. Same protocol + latency.
- [ ] Own recordings: training people (gestures + natural talking) and 20+ separate test people.
- [ ] Public-only vs public + own training data.
- [ ] Final frozen operating point and results on the held-out test set (headline: false
      triggers/min during natural speech, per person and per room).
- [ ] End-to-end latency measured live.

---

## 8. Entry 2026-11-26: drawing feature studied (scope change)
- Studied the open-source **Gesture_drawing** project (Suhani Patel): fully rule-based finger-up/down
  logic on MediaPipe landmarks; index finger = draw, index + thumb = erase, open palm = clear.
  Full analysis in DRAWING_ANALYSIS.md.
- **Decision:** remove zoom in/out; add a draw/highlight mode. Final app = swipes (CNN) + drawing (rules).
- Adaptations planned for presenters (why the original can't be used as-is): single-frame triggers
  -> held mode-entry gesture; open-palm instant clear -> removed / long hold; no pen-up state ->
  pen up = index + middle; y-axis finger test -> orientation-independent angles; no stroke
  smoothing -> One Euro filter; draws on camera window -> PowerPoint pen/highlighter via mouse
  control; swipes suspended in draw mode.
- Report: credit the original project; it has no licence file, so we reimplement rather than copy.

## 9. Entry 2026-11-26: ML component for draw mode
- Decision: draw mode's hand-shape decisions (pen down / pen up / enter / exit / none) become a
  learned pose classifier on landmarks, with the original project's finger-up rules as the baseline.
- Why: rules assume an upright hand and fire on single frames; the classifier (with rotation
  augmentation) should hold up on tilted hands and different people. Planned evaluation: per-class
  F1, accuracy by hand angle, accidental strokes / draw-mode entries per minute of talking.

## Entry 2026-11-27: final gesture set = next, previous, highlight, erase
- Decision (user): keep next / previous (1D CNN swipes); add HIGHLIGHT (index finger points and traces
  over the slide) and ERASE (fist held -> PowerPoint E); remove zoom, pause, pointer and play.
  Supersedes the 2026-11-26 draw-mode classes (pen_up / enter / exit dropped).
- No training (user): models/motion.joblib unchanged; its zoom classes now map to no action
  (gating.GateConfig.motion_actions has only the swipes). IPN numbers in results/motion_comparison.md
  still include zoom; swipe-only re-run is a TODO.
- Recorder (record_own.py / recorder_app.py) now prompts exactly these four gestures
  (highlight 4 s, others 3 s). Earlier guided debug session (2026-11-26, logs/debug_sessions/):
  2/16 gestures right, hand tracked in only ~60% of frames - tracking, not the classifier, is the bottleneck.
- Erase in gating: static pose "fist" -> "erase" (needs a pose model; none exists). Highlight not in controller yet.

## Entry 2026-11-27 (later): no motion detection - all four commands are held poses
- Decision (user): "we dont want motion detection". Next / previous = held fist with index + middle
  finger pointing to the person's own right / left (classes two_right / two_left); highlight = index
  point + trace; erase = held fist. Supersedes the swipe (IPN throw) version of next / previous above.
- Code: GateConfig.static_actions = {two_right: next, two_left: prev, fist: erase}; motion_actions
  empty by default; CNN tools use gating.SWIPE_ACTIONS. Recorder prompts the new shapes. 35 tests pass.
- Consequence: the 1D CNN (IPN) is no longer part of the app; it stays as a documented experiment.
  A pose model is now the core model - none trained yet (no training until the user allows it).
- Data question raised: HaGRID can be downloaded per class (fist, one / point, two_up, no_gesture);
  no sideways-pointing class exists.


## Entry 2026-11-27 (latest): next / previous = sideways thumbs from rotated HaGRID
- Decision (user): next = thumb pointing to own right, previous = thumb pointing to own left.
  Supersedes the index + middle (two_right / two_left) version from earlier the same day.
- Why: a public dataset with lots of data exists for thumbs - HaGRIDv2 `like` / `dislike`
  (1,086,158 images in total, 65,977 people; `no_gesture` includes natural gesticulation).
  No public dataset has sideways thumbs, so we synthesise them: rotate `like` images 90 deg
  clockwise (thumb -> right in the image) and `dislike` 90 deg clockwise (thumb -> left), then run
  MediaPipe on the rotated images. Sideways thumbs are rare in natural talk; upright thumbs
  up / down stay "none".
- Report point: trained on synthetic rotated images, tested on real sideways thumbs from our own
  recordings - measure that gap.
- Highlight / erase unchanged (point / fist); open question whether to switch to two_up / rock.

## Entry 2026-11-27 (18:18): pen workflow
- Decision (user): "ok" sign = pen on; index finger up = write (rule-based, from the Gesture_drawing
  project's finger-up logic); closed fist = pen off + instant erase of all ink. Next / previous stay
  sideways thumbs.
- Design reasoning: the fist only acts inside pen mode, so natural fists while talking are harmless;
  the ok sign is uncommon in talk and held ~1 s. Writing stays rule-based (continuous cursor),
  while the discrete command poses (thumb_right, thumb_left, ok, fist, none) are the ML classifier,
  trained on HaGRID (`like` / `dislike` rotated, `ok`, `fist`, `no_gesture` + other shapes as negatives).
- Report: rules vs ML split is deliberate; credit Gesture_drawing for the writing logic.

## Entry 2026-11-27: HaGRID pose dataset built (no training)
- Source: HaGRID 500k / 384p sample (data/hagrid/hagrid-sample-500k-384p; 18 classes, ~28k images
  each, portrait 384x512, people at a distance, hands ~60-80 px). No official split -> 5-fold CV
  grouped by user_id later.
- Mirroring check: annotations are self-consistent (leading_hand "left" box lies to the image RIGHT
  of the relaxed hand in ~98% of like/dislike/fist/ok images, e.g. like 3155 vs 57), and MediaPipe
  handedness agrees with leading_hand in 97% of 373 detected crops - but neither proves the
  orientation. Visual check of 24 like/dislike photos (debug/hagrid_mirror_check_1/2.jpg): a shop
  sign reads BACKWARDS in one (mirrored), a "Superdry" T-shirt reads correctly in another (not
  mirrored) -> the sample MIXES both. Decision: labels follow the thumb direction IN THE IMAGE,
  which is what our un-flipped webcam sees, so mirroring doesn't affect them.
- Final mapping: like rotated 90 cw -> thumb to image right -> thumb_left = PREVIOUS;
  dislike rotated 90 cw -> thumb to image left -> thumb_right = NEXT. ok -> ok, fist -> fist.
  none = 14 other gesture classes (1,700 boxes each), upright like / dislike (1,700 each; thumbs
  up/down happen while talking), relaxed second hands "no_gesture" (5,000).
- Extraction (extract_hagrid_pose.py --plan, --shard i/6, --merge; 6 shards because only ~1.4 GB RAM
  was free and a worker peaks at ~170 MB; 32.5 min): square crop = box side x 2, black padding,
  resized to 256 px, rotated, MediaPipe HandLandmarker IMAGE mode (2 hands, min conf 0.3, hand
  nearest the crop centre kept). Saved raw landmarks + handedness, crop geometry, source, rotation,
  user_id -> data/hagrid_pose.npz. Report: logs/hagrid_pose_merge.log.

| label | crops | detected | rate | users |
|---|---|---|---|---|
| thumb_left | 27,721 | 25,593 | 92.3% | 6,945 |
| thumb_right | 28,536 | 26,137 | 91.6% | 7,420 |
| ok | 27,999 | 27,023 | 96.5% | 7,256 |
| fist | 27,759 | 23,073 | 83.1% | 7,289 |
| none | 32,200 | 29,750 | 92.4% | 7,507 |
| all | 144,215 | 131,576 | 91.2% | 17,434 |

  none detection by source: 80.0% (no_gesture, relaxed hands) to 98.5% (palm).
- Sanity check on ALL detected crops (thumb MCP -> tip direction): thumb_left points image-right in
  95.2% (image-left 0.1%); thumb_right points image-left in 85.0% (image-right 0.5%; the rest
  up/down - thumbs-down photos are less clean); upright like points up 94.9%, upright dislike
  down 85.3%. Examples with landmarks: debug/hagrid_<label>.png.
- Stopped here for the user's review: no model trained.



## 2026-11-27 - Recorder v2 for the final gesture set
- What: record_own.py / recorder_app.py now prompt the final gestures instead of the
  two-finger version: NEXT = sideways thumb to the participant's own right (class
  thumb_right), PREVIOUS = thumb to own left (thumb_left), PEN ON = OK sign (ok), WRITE =
  index finger traces for 5 s (write, rule-based), PEN OFF + ERASE = fist (fist). Optional
  hard negatives THUMBS UP / THUMBS DOWN (class none) - people make them while talking and
  they must not change slides. Default script: 5 commands x 3 reps (~4 min).
- Why: the recorder has to match the classes of the HaGRID pose dataset
  (extract_hagrid_pose.LABELS) so own recordings can be the test set (and optionally extra
  training data, "public only" vs "public + ours").
- Where: own recordings now go to a separate top-level folder recordings/<split>/<session_id>/
  (index recordings/sessions.csv) instead of data/own/ (no sessions had been recorded yet).
  Train/test separation by participant and room is unchanged. Each meta.json stores the
  prompt -> model-class mapping (tool "record_own.py v2").
- Tests: 40 pass (new test: recorder classes are a subset of the pose-dataset labels).


## 2026-11-28 - Recorder: live MediaPipe overlay; red ink
- What: the recorder preview now draws the MediaPipe hand landmarks plus a rough rule-based
  readout (thumb direction from the person's point of view, fingers up, shape guess such as
  "thumb right -> NEXT"), and a red trail of the index fingertip while "index up" is seen.
  MediaPipe (VIDEO mode) runs in a background thread on a 640 px copy of the newest frame, so the
  recording fps is not affected; video.mp4 stays raw (overlay is preview only). meta.json stores
  the preview hand-detection rate (diagnostic only, not ground truth). --no-overlay / app checkbox.
- Why: the user wants to see what MediaPipe detects while making each gesture.
- Decision (user, 2026-11-28): pen ink colour = RED in the app's pen mode (to build:
  SlideShowView.PointerColor via PowerPoint COM).
- Tests: 42 pass (new: shape readout on synthetic hands, overlay flag through the app).

## 2026-11-28 - Recorder preview: persistent ink, steadier thumb readout
- Ink (user request): preview ink now STAYS on screen - every "index up" adds a red stroke,
  lifting the finger or losing the hand only ends the stroke; a fist held 1.0 s wipes all ink
  (progress bar shown). Same behaviour planned for the app's pen mode (PowerPoint ink stays
  until E). record_own.InkCanvas.
- Next/previous readout was unreliable (user feedback). Rule changes in describe_shape
  (preview aid only, not the pose model; no own recordings were used to choose them):
  sideways window widened from +/-35 to +/-50 deg of horizontal; "finger up" needs tip/PIP
  wrist-distance ratio > 1.2 (was 1.1) so curled fingers of a turned fist don't block it;
  "thumb out" = tip > 0.5 hand sizes from the index knuckle and > 0.4 from the curled index /
  middle middle joints; majority vote over the last 7 detections (GuessSmoother); the thumb
  angle is shown on screen. The real next/previous decision will come from the trained pose
  classifier (HaGRID), not these rules.
- Tests: 44 pass.

## 2026-11-28 - Recorder preview: pen mode only after OK sign; resizable window
- User decision: the pen activates ONLY with the pen-on sign. record_own.InkCanvas is now the
  pen workflow: pen starts OFF (index up draws nothing, fist ignored); OK sign held 1.0 s ->
  pen ON; index up draws red ink that stays; fist held 1.0 s -> erase all + pen OFF. On-screen
  PEN ON/OFF badge and hold-progress bars. The app's pen mode (controller.py, not built) will
  follow the same state machine.
- Camera window is now resizable / maximizable (cv2.WINDOW_NORMAL | WINDOW_KEEPRATIO);
  f toggles full screen. Recording is unaffected (video.mp4 stays raw, full resolution).
- Tests: 44 pass.

## 2026-11-28 - Recorder: thumbs up / down prompts removed
- User decision: the optional THUMBS UP / THUMBS DOWN prompts (class none) are removed from
  record_own.GESTURES and the app. Prompts are now only next, prev, pen_on, write, pen_off.
  (Upright thumbs still count as none in the HaGRID pose dataset.)

## 2026-11-28 - Recorder: pen on / pen off hold time 1 s -> 2 s
- User decision: OK sign (pen on) and fist (erase + pen off) must now be held 2.0 s
  (record_own.PEN_HOLD_S) in the preview pen workflow. Their prompts stay on screen 4 s (was 3 s)
  so the hold fits. Planned app pen mode: same 2 s holds.

## Entry 2026-11-28: web recorder for collecting data outside the lab
- Built web_recorder/ (static site) so participants can record in different places and on different
  devices (laptop / phone, inside / outside) - supports the proposal's variety of rooms, lighting and
  camera positions. Same prompts, readout and pen workflow as the desktop recorder; parity test on
  3,000 synthetic hands: 0 mismatches between logic.js and record_own.describe_shape.
- Records raw un-mirrored video without audio plus a JSON with metadata, prompt timestamps
  (ground truth), mark_bad events and preview landmarks. Tested end to end in headless Chrome with a
  fake camera: 1280x720 H.264 video, prompt timings matched the schedule, pen on / write / erase worked.
- Cloud upload is a placeholder (cloud.js); files are downloaded for now.

## Entry 2026-11-28: desktop recorder simplified to match the website
- recorder_app.py / record_own.py now collect the same details as the web recorder: name,
  inside / outside, place, laptop / phone, signing hand (+ optional lighting, session type,
  repeats per sign). Participant codes, split, room, camera position and other advanced settings
  were removed so both tools produce comparable metadata.
- Train / test assignment moved to after recording (one split per person and per place);
  older sessions keep their columns in recordings/sessions.csv. 13 recorder tests pass.
