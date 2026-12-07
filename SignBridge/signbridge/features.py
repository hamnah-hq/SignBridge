"""Turn MediaPipe hand landmarks into a fixed-length feature vector.

Feature vector (129 numbers):
  * 63 for the LEFT hand  = 21 landmarks x (x, y, z), zeros if that hand is missing
  * 63 for the RIGHT hand = same
  * 3 for the offset between the two wrists (zeros unless both hands are visible)

Each hand is made independent of WHERE it is in the picture and HOW BIG it is:
  1. subtract the wrist position (landmark 0), so the wrist becomes (0, 0, 0)
  2. divide by the largest distance from the wrist, so hand size no longer matters
Rotation is NOT removed, because the orientation of the hand is part of a sign.
"""
import numpy as np

HANDS = ("Left", "Right")
AXES = ("x", "y", "z")
N_LANDMARKS = 21

FEATURE_NAMES = (
    [f"{h[0]}{i}_{a}" for h in HANDS for i in range(N_LANDMARKS) for a in AXES]
    + ["off_x", "off_y", "off_z"]
)
N_FEATURES = len(FEATURE_NAMES)  # 129


def landmarks_to_array(hand_landmarks, width, height):
    """MediaPipe gives x, y in 0..1 (relative to the image). Convert to pixel units."""
    return np.array(
        [[lm.x * width, lm.y * height, lm.z * width] for lm in hand_landmarks.landmark],
        dtype=np.float32,
    )


def hands_from_results(results, width, height):
    """Return {"Left": (21,3) array, "Right": (21,3) array} for the hands that were found.

    The frame must already be mirrored (selfie view) so that MediaPipe's Left/Right
    label matches the person's real left/right hand.
    """
    hands, scores = {}, {}
    if not results.multi_hand_landmarks:
        return hands
    for lms, handed in zip(results.multi_hand_landmarks, results.multi_handedness):
        label = handed.classification[0].label
        score = handed.classification[0].score
        if label in hands and scores[label] >= score:
            continue  # two detections got the same label: keep the more confident one
        hands[label] = landmarks_to_array(lms, width, height)
        scores[label] = score
    return hands


def normalize_hand(points):
    """points: (21, 3) array -> (63,) normalized vector and the hand's scale."""
    relative = points - points[0]
    scale = float(np.linalg.norm(relative, axis=1).max())
    if scale < 1e-6:
        scale = 1.0
    return (relative / scale).reshape(-1), scale


def build_features(hands):
    """hands: dict from hands_from_results. Returns a (129,) float32 vector, or None if no hand."""
    if not hands:
        return None
    parts, scales, wrists = [], [], {}
    for name in HANDS:
        if name in hands:
            vec, scale = normalize_hand(hands[name])
            parts.append(vec)
            scales.append(scale)
            wrists[name] = hands[name][0]
        else:
            parts.append(np.zeros(N_LANDMARKS * 3, dtype=np.float32))
    if len(wrists) == 2:
        offset = (wrists["Right"] - wrists["Left"]) / np.mean(scales)
    else:
        offset = np.zeros(3, dtype=np.float32)
    parts.append(offset.astype(np.float32))
    return np.concatenate(parts).astype(np.float32)
