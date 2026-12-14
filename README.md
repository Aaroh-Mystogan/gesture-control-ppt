# Hand-gesture control for PowerPoint

CS 441 (UIUC, Fall 2026) final project by Aaroh Verma, Devdatta Patil, Kshiteesh Bharadwaj and Bharat.

A webcam system that lets a presenter control slides with held hand shapes, without a clicker, while ignoring the hand movements people make when they talk. A slide that changes by mistake is worse than a gesture that has to be repeated, so our headline metric is false triggers per minute of natural speech.

## Gestures

| Command | Hand shape |
| --- | --- |
| Next slide | Fist with the thumb pointing sideways to your own right |
| Previous slide | Same, thumb to your own left |
| Pen on | OK sign, held about 2 s |
| Write | Index finger up (pen mode only); red ink follows the fingertip |
| Pen off and erase all | Closed fist, held about 2 s (pen mode only) |

Upright thumbs count as "none", because people make them while talking.

## How it works

1. MediaPipe HandLandmarker gives 21 landmarks per frame. We use landmarks only, never pixels.
2. A per-frame classifier maps the landmarks to one of six classes: none, next, prev, ok, write, fist.
3. A hold-logic state machine turns the stream of classes into at most one action, so a shape has to be held for a set time before anything happens.

We compare two per-frame classifiers under the same hold logic:

- **Rules baseline:** hand-written geometry on the landmarks (finger extension ratios, thumb direction, pinch distance).
- **Learned classifier:** an MLP trained on landmarks from the public HaGRID dataset (about 131,000 hands from 17,000 people). Next and previous are trained on HaGRID thumbs rotated 90 degrees, since no public dataset has sideways thumbs.

## Evaluation

The test data is our own: sessions recorded with our web and desktop recorders, split by person into validation and test sets. Results are in `results/`, and the full write-up is in the project report. The recordings contain participants' faces and are not published, so they are not in this repository.

## Repository layout

| Path | Contents |
| --- | --- |
| `final_gestures.py` | Rule-based classifier and hold logic |
| `pose_model.py`, `train_pose.py` | Learned classifier: features and training |
| `evaluate_own.py`, `compare_models.py`, `tune_logic.py` | Evaluation on our own recordings, model comparison, tuning |
| `gesture_demo.py` | Demo window that shows what each gesture would do on a simulated deck |
| `record_own.py`, `recorder_app.py`, `import_web_sessions.py` | Desktop recorder and importer for web recorder sessions |
| `extract_*.py`, `landmarker.py` | Landmark extraction from public datasets |
| `features.py`, `motion_models.py`, `train.py`, `evaluate_ipn_events.py` | Earlier swipe-gesture experiment on IPN Hand (not part of the final system) |
| `models/` | Trained classifiers |
| `results/` | Result files behind the report |
| `tests/` | Unit tests |

## Credits

Landmarks: Google MediaPipe. Training data: HaGRID. The pen-writing rule is adapted from the idea in the open-source Gesture_drawing project by Suhani Patel (reimplemented, not copied).
