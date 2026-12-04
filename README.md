# Gesture control for PowerPoint

Train on public data (IPN Hand for motion), test on our own recordings, and drive a
PowerPoint slide show from a webcam.

All gestures are held hand shapes (no motion):

| Gesture (held ~0.8 s) | Action |
|---|---|
| Fist, index + middle finger pointing to your right | Next slide |
| Same, pointing to your left | Previous slide |
| Index finger points and traces | Highlight on the slide (not built yet) |
| Fist | Erase ink (E) |

A pose model is needed for these and is not trained yet.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
mkdir models data
```

Download the MediaPipe hand model into `models/hand_landmarker.task`:
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

Check the core logic works: `python -m pytest tests`

## 1. Get the data

- **HaGRIDv2**: use the download script in the official HaGRID GitHub repo
  (`hukenovs/hagrid`). The 512px version is enough; you only need the
  `palm, fist, like, one, no_gesture` classes plus annotations.
- **IPN Hand**: from https://gibranbenitez.github.io/IPN_Hand download the MP4
  videos (5 .tgz files, 4.6 GB) and the annotations. CC BY 4.0, no account needed.
- *(Optional)* **Jester** via Qualcomm (account required) - `extract_jester.py`.

## 2. Extract features (slow: runs MediaPipe over every image/frame)

Try a small run first (`--max-per-class 200`) to confirm paths are right.

```bash
python extract_hagrid.py --images-root PATH/hagrid/images --annotations-root PATH/hagrid/annotations --split train --out data/pose_train.npz
python extract_hagrid.py --images-root PATH/hagrid/images --annotations-root PATH/hagrid/annotations --split val   --out data/pose_val.npz --max-per-class 1000

# IPN Hand lives in data/ipn/videos (*.avi) and data/ipn/annotations - these are the defaults
# All 200 videos are used for training (our own recordings are the test set)
python extract_ipn.py --check
python extract_ipn.py                    # MediaPipe once -> data/ipn_tracks/<video>.npz
#   faster: run K copies in parallel, e.g. for i in 1..10: python extract_ipn.py --shard i/10
python build_motion_dataset.py --window-s 1.5 --out data/motion_all_w1.5.npz   # cached tracks -> windows + features
python debug_ipn_clips.py                # optional: debug/<class>.mp4 + per-class motion stats
```

If HaGRID images aren't found, adjust `--image-pattern` to your folder layout.

## 3. Train

```bash
python train.py --train data/pose_train.npz   --val data/pose_val.npz   --negative no_gesture --augment --out models/pose.joblib
python train.py --train data/motion_all_w1.5.npz --cv 5 --negative none --model cnn     --gate-threshold 0.7 --gate-confirm 0.1 --out models/motion.joblib     # 1D CNN (PyTorch, GPU if available)
```

`--cv 5` reports cross-validation grouped by person, then fits the final model on all
the data. Then check the whole motion path at event level (out-of-fold models
replayed through `gating.Gate` frame by frame) and sweep threshold / confirm time:

```bash
python evaluate_ipn_events.py --data data/motion_all_w1.5.npz --model cnn   # -> results/ipn_events_cnn_*.csv
```

Use these to choose `pose_threshold` / `motion_threshold` / `motion_confirm_s` in
`gating.py`, then **freeze them** before testing on your own data.

After a `features.py` change: bump `FEATURE_VERSION`, re-run `build_motion_dataset.py`
and `train.py` (no MediaPipe needed).

## Record our own data

Only after the participant has signed the consent form. Same questions as the website
(`web_recorder/`): name, inside / outside, place name, laptop / phone, signing hand
(More options: lighting, session type, repeats per sign).

Easiest: `python recorder_app.py` (a simple form + session list; it launches
record_own.py). Or directly:

```bash
# signs + talking (~4 min): next = thumb to your right, previous = thumb to your left,
# pen on = OK sign, write = index finger, pen off + erase = fist
python record_own.py --name "Alex Smith" --location indoor --place "dorm room" --device laptop --consent-on-file
# talking only, no signs (3 min of negative footage)
python record_own.py --name "Alex Smith" --location indoor --place "dorm room" --device laptop --consent-on-file --mode talk
```

Sessions go to `recordings/<session_id>/` (video, `frames.csv`, `events.csv`, `meta.json`)
with the index `recordings/sessions.csv`. Train / test is assigned later, keeping each person
and each place in one split (`record_own.check_split`). Older sessions in
`recordings/train/` stay as they are. Keys: SPACE start/pause, x = I missed that sign,
m = marker, q = stop.

## 4. Run live

```bash
python controller.py --dry-run   # prints actions, sends nothing
python controller.py             # PowerPoint must be in Slide Show and focused
```

In dry-run, check swipe direction. If next/prev are reversed, swap them in
`GateConfig.motion_actions`.

## Files

| File | Purpose |
|---|---|
| `features.py` | Pose + motion features (shared by everything) |
| `landmarker.py` | MediaPipe HandLandmarker wrapper |
| `extract_hagrid.py` / `extract_jester.py` | Public data → feature files |
| `extract_ipn.py` | IPN videos → cached landmark tracks (`--shard i/K` for parallel runs) |
| `build_motion_dataset.py` | Cached IPN tracks → motion windows/features (`--compare` reproduction check) |
| `evaluate_ipn_events.py` | Out-of-fold event-level evaluation on IPN + threshold/confirm sweep |
| `debug_ipn_clips.py` | Annotated IPN example clips + "what moves" statistics |
| `webcam_motion_test.py` | Try the motion model on your webcam (no keys sent; not for tuning) |
| `recorder_app.py` | Recorder app (form + session list) on top of record_own.py |
| `record_own.py` | Record own sessions (scripted prompts / natural talking) with logged ground truth |
| `motion_models.py` | Motion model zoo (RF/MLP/boosting/ensemble, 1D CNN), mirror augmentation, model input |
| `merge_shards.py` | Merges per-shard feature files (older shard workflow) |
| `train.py` | Train + per-class report + threshold sweep |
| `gating.py` | Persistence, pose gate, cooldown (each switchable for ablations) |
| `controller.py` | Webcam loop → PowerPoint keys |
| `tests/` | Logic tests that need no camera or data |
