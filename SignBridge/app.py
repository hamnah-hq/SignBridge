"""SignBridge live application: webcam -> MediaPipe -> classifier -> sign + Urdu meaning.

Usage:   python app.py                 (Random Forest)
         python app.py --model mlp
         python app.py --speak         (optional: speak the Urdu word with gTTS, needs internet)
Keys:    Q quit | 1-9 choose the sign you are about to test | SPACE log one live trial
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from signbridge import config, urdu_text
from signbridge.recognizer import HandTracker, Smoother, SignClassifier

PANEL_W = 300


def speak(text):
    """Optional: read the Urdu word aloud (Google TTS, needs internet). Runs in a thread."""
    def run():
        try:
            from gtts import gTTS
            cache = Path(tempfile.gettempdir()) / "signbridge_tts"
            cache.mkdir(exist_ok=True)
            path = cache / (hashlib.md5(text.encode("utf-8")).hexdigest() + ".mp3")
            if not path.exists():
                gTTS(text=text, lang="ur").save(str(path))
            if sys.platform.startswith("win"):
                os.startfile(str(path))
            elif sys.platform == "darwin":
                subprocess.Popen(["afplay", str(path)])
            else:
                subprocess.Popen(["mpg123", "-q", str(path)])
        except Exception as exc:  # speech is optional, never crash the app
            print("[speak] failed:", exc)
    threading.Thread(target=run, daemon=True).start()


def render(frame, panel_h, info, signs, lookup, stable, intended, fps):
    """Compose camera frame + side panel and draw all text with Pillow."""
    h, w = frame.shape[:2]
    canvas = np.zeros((h, w + PANEL_W, 3), np.uint8)
    canvas[:, :w] = frame
    canvas[:, w:] = (35, 35, 35)
    img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)

    d.rectangle([0, 0, w, 96], fill=(0, 0, 0))
    if stable is not None:
        s = lookup.get(stable, {"english": stable, "urdu": ""})
        urdu_text.draw_text(d, (12, 6), f"{s['english']}   ({info['conf'] * 100:.0f}%)", 34, (0, 255, 0))
        urdu_text.draw_text(d, (12, 48), s["urdu"], 40, (0, 255, 0), urdu=True)
    else:
        urdu_text.draw_text(d, (12, 28), info["message"], 32, (200, 200, 200))

    urdu_text.draw_text(d, (w + 14, 8), "Supported signs", 24, (255, 255, 0))
    y = 48
    for i, sg in enumerate(signs):
        active = sg["key"] == stable
        if active:
            d.rectangle([w + 6, y - 4, w + PANEL_W - 6, y + 40], fill=(0, 90, 0))
        urdu_text.draw_text(d, (w + 14, y), f"{i + 1}. {sg['english']}", 20, (255, 255, 255))
        urdu_text.draw_text(d, (w + 160, y), sg["urdu"], 22, (255, 255, 255), urdu=True)
        y += 46
    urdu_text.draw_text(d, (w + 14, h - 90), f"FPS: {fps:.0f}", 20, (255, 255, 255))
    test_line = f"Testing sign: {lookup[intended]['english']}" if intended else "Press 1-9 to pick a sign to test"
    urdu_text.draw_text(d, (w + 14, h - 62), test_line, 16, (255, 200, 0))
    urdu_text.draw_text(d, (w + 14, h - 38), "SPACE = log trial   Q = quit", 16, (180, 180, 180))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="rf", choices=["rf", "mlp"])
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.6, help="minimum confidence to show a sign")
    ap.add_argument("--smooth", type=int, default=7, help="frames used for majority vote")
    ap.add_argument("--speak", action="store_true")
    args = ap.parse_args()

    if not (config.MODELS_DIR / f"{args.model}.joblib").exists():
        raise SystemExit("No trained model found. Run train.py first.")
    clf = SignClassifier(args.model)
    tracker = HandTracker()
    smoother = Smoother(args.smooth)
    signs, lookup = config.SIGNS, config.sign_lookup()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam. Try --camera 1.")

    intended, last_spoken = None, None
    trials, latencies = [], []
    fps, t_prev = 0.0, time.perf_counter()
    stable, info = None, {"conf": 0.0, "message": "Show a sign to the camera"}

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        frame = cv2.flip(frame, 1)
        results, feats = tracker.process(frame)
        tracker.draw(frame, results)

        candidate = None
        if feats is None:
            info = {"conf": 0.0, "message": "No hand detected"}
        else:
            label, conf = clf.predict(feats)
            if conf >= args.threshold:
                candidate, info = label, {"conf": conf, "message": ""}
            else:
                info = {"conf": conf, "message": "Not sure - hold the sign steady"}
        stable = smoother.update(candidate)
        latencies.append((time.perf_counter() - t0) * 1000)

        if args.speak and stable is not None and stable != last_spoken:
            speak(lookup.get(stable, {}).get("urdu", stable))
        last_spoken = stable

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6)) if fps else 1.0 / max(now - t_prev, 1e-6)
        t_prev = now

        cv2.imshow("SignBridge", render(frame, frame.shape[0], info, signs, lookup, stable, intended, fps))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if ord("1") <= key <= ord("9") and key - ord("1") < len(signs):
            intended = signs[key - ord("1")]["key"]
        if key == ord(" ") and intended is not None:
            predicted = stable if stable is not None else "none"
            trials.append([time.strftime("%H:%M:%S"), intended, predicted, round(info["conf"], 3), int(predicted == intended)])
            print(f"trial: intended={intended} predicted={predicted} -> {'OK' if predicted == intended else 'WRONG'}")

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()

    config.RESULTS_DIR.mkdir(exist_ok=True)
    if trials:
        log = config.RESULTS_DIR / "live_test_log.csv"
        new = not log.exists()
        with open(log, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "intended", "predicted", "confidence", "correct"])
            w.writerows(trials)
        print(f"Logged {len(trials)} live trials to {log}")
    if latencies:
        perf = {"model": args.model, "frames": len(latencies),
                "mean_processing_ms_per_frame": round(float(np.mean(latencies)), 2),
                "approx_fps_from_processing_time": round(1000 / float(np.mean(latencies)), 1)}
        (config.RESULTS_DIR / "realtime_performance.json").write_text(json.dumps(perf, indent=2))
        print("Real-time performance:", perf)


if __name__ == "__main__":
    main()
