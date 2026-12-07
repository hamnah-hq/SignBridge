"""Smoke tests: check that the code runs end to end.

IMPORTANT: these tests use SYNTHETIC (randomly generated) landmarks, created in a temporary
folder. They prove the code works, nothing more. They say NOTHING about how well real signs
are recognized, and this fake data must never be used in the project dataset or the report.
Run:  python -m pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from signbridge import config, features  # noqa: E402

PEOPLE = ["p1", "p2", "p3", "p4", "p5"]


def fake_hand(base, rng, person_shift):
    angle = person_shift * 0.2
    rot = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    pts = base @ rot.T + rng.normal(0, 0.04, base.shape)
    return (pts * (80 + 10 * person_shift) + rng.uniform(100, 400, 3)).astype(np.float32)


def make_fake_csv(path, per_cell=40):
    rng = np.random.RandomState(0)
    bases = {s["key"]: rng.normal(0, 1, (21, 3)) for s in config.SIGNS}
    rows = []
    for i, person in enumerate(PEOPLE):
        for sign, base in bases.items():
            for _ in range(per_cell):
                vec = features.build_features({"Right": fake_hand(base, rng, i)})
                rows.append([person, sign] + vec.tolist())
    pd.DataFrame(rows, columns=["person", "sign"] + features.FEATURE_NAMES).to_csv(path, index=False)


def test_feature_length_and_none():
    assert features.N_FEATURES == 129
    assert features.build_features({}) is None


def test_features_ignore_position_and_size():
    rng = np.random.RandomState(1)
    pts = rng.normal(0, 1, (21, 3)).astype(np.float32)
    a = features.build_features({"Right": pts})
    b = features.build_features({"Right": pts * 3.0 + np.array([50, -20, 5], np.float32)})
    assert np.allclose(a, b, atol=1e-4)


def test_two_hands_adds_offset():
    rng = np.random.RandomState(2)
    left, right = rng.normal(0, 1, (21, 3)), rng.normal(0, 1, (21, 3)) + 5
    f = features.build_features({"Left": left.astype(np.float32), "Right": right.astype(np.float32)})
    assert np.any(f[-3:] != 0)


def test_train_evaluate_end_to_end(tmp_path):
    import evaluate
    import train
    csv_path = tmp_path / "landmarks.csv"
    make_fake_csv(csv_path)
    models, results = tmp_path / "models", tmp_path / "results"
    train.main(["--data", str(csv_path), "--models-dir", str(models), "--fast"])
    evaluate.main(["--data", str(csv_path), "--models-dir", str(models), "--results-dir", str(results)])
    for name in ["metrics.json", "summary.md", "confusion_matrix_rf.png", "model_comparison.png",
                 "leave_one_person_out.csv", "rf_feature_importance.png"]:
        assert (results / name).exists(), name


def test_person_split_needs_three_people(tmp_path):
    import train
    csv_path = tmp_path / "landmarks.csv"
    make_fake_csv(csv_path, per_cell=5)
    df = pd.read_csv(csv_path)
    df[df.person.isin(["p1", "p2"])].to_csv(csv_path, index=False)
    with pytest.raises(SystemExit):
        train.main(["--data", str(csv_path), "--models-dir", str(tmp_path / "m")])


def test_tracker_on_blank_frame_finds_no_hand():
    from signbridge.recognizer import HandTracker
    tracker = HandTracker(static_image_mode=True)
    _, feats = tracker.process(np.zeros((240, 320, 3), np.uint8))
    tracker.close()
    assert feats is None


def test_urdu_text_draws_pixels():
    from PIL import Image, ImageDraw
    from signbridge import urdu_text
    if urdu_text.find_font_path() is None:
        pytest.skip("no font installed")
    img = Image.new("RGB", (300, 80))
    urdu_text.draw_text(ImageDraw.Draw(img), (10, 10), "شکریہ", 40, urdu=True)
    assert np.array(img).sum() > 0
