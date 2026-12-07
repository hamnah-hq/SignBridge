"""Thin wrappers around MediaPipe (hand tracking) and the trained scikit-learn model."""
import json
from collections import Counter, deque

import cv2
import joblib
import mediapipe as mp
import numpy as np

from . import config, features


class HandTracker:
    """Finds hands in a BGR frame and returns the feature vector for that frame."""

    def __init__(self, static_image_mode=False):
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=config.MAX_HANDS,
            min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )

    def process(self, frame_bgr):
        """frame_bgr must already be mirrored. Returns (mediapipe_results, features or None)."""
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)
        hands = features.hands_from_results(results, width, height)
        return results, features.build_features(hands)

    @staticmethod
    def draw(frame_bgr, results):
        if results.multi_hand_landmarks:
            for lms in results.multi_hand_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame_bgr, lms, mp.solutions.hands.HAND_CONNECTIONS
                )

    def close(self):
        self._hands.close()


class SignClassifier:
    """Loads models/<name>.joblib and predicts (label, confidence) for one feature vector."""

    def __init__(self, name="rf", models_dir=None):
        models_dir = models_dir or config.MODELS_DIR
        self.model = joblib.load(models_dir / f"{name}.joblib")
        self.classes = list(self.model.classes_)
        meta_path = models_dir / "meta.json"
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    def predict(self, feats):
        proba = self.model.predict_proba(feats.reshape(1, -1))[0]
        idx = int(np.argmax(proba))
        return self.classes[idx], float(proba[idx])


class Smoother:
    """Majority vote over the last N frames, to stop the label flickering.

    A frame with no hand or a low-confidence prediction is stored as None.
    The output is the most common label, but only if it holds a majority.
    """

    def __init__(self, size=7):
        self.size = size
        self.buffer = deque(maxlen=size)

    def update(self, label):
        self.buffer.append(label)
        winner, count = Counter(self.buffer).most_common(1)[0]
        return winner if (winner is not None and count > self.size // 2) else None
