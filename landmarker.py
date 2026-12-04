"""Thin wrapper around the MediaPipe Tasks HandLandmarker."""
from pathlib import Path

import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
DEFAULT_MODEL = Path(__file__).parent / "models" / "hand_landmarker.task"


class HandTracker:
    """mode='image' : independent detection per image (datasets)
       mode='video' : uses temporal tracking, needs increasing timestamps (live)"""

    def __init__(self, model_path=DEFAULT_MODEL, mode="image", num_hands=1,
                 min_detection=0.5, min_tracking=0.5):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_path} not found. Download it from:\n  {MODEL_URL}")
        running = (vision.RunningMode.IMAGE if mode == "image"
                   else vision.RunningMode.VIDEO)
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=running,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection,
            min_hand_presence_confidence=min_detection,
            min_tracking_confidence=min_tracking,
        )
        self.mode = mode
        self._lm = vision.HandLandmarker.create_from_options(opts)

    def detect(self, rgb, timestamp_ms=None):
        """rgb: HxWx3 uint8 RGB. Returns (landmarks (21,3), 'Left'|'Right') or None.

        If several hands are found, returns the largest (closest to the camera).
        """
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=np.ascontiguousarray(rgb))
        if self.mode == "image":
            res = self._lm.detect(image)
        else:
            res = self._lm.detect_for_video(image, int(timestamp_ms))
        if not res.hand_landmarks:
            return None

        def area(hand):
            xs = [p.x for p in hand]
            ys = [p.y for p in hand]
            return (max(xs) - min(xs)) * (max(ys) - min(ys))

        i = max(range(len(res.hand_landmarks)),
                key=lambda k: area(res.hand_landmarks[k]))
        lms = np.array([(p.x, p.y, p.z) for p in res.hand_landmarks[i]],
                       dtype=np.float32)
        return lms, res.handedness[i][0].category_name

    def close(self):
        self._lm.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
