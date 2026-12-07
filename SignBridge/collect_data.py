
"""Record hand-landmark samples into collected/<person>_landmarks.csv.

Usage:   python collect_data.py --person p1
Keys:    1-9 choose sign | SPACE start/stop recording | Q quit
"""

import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from signbridge import config, features, urdu_text
from signbridge.recognizer import HandTracker


def append_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        if new_file:
            writer.writerow(["person", "sign"] + features.FEATURE_NAMES)

        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--person",
        required=True,
        help="Participant ID, e.g. p1, p2, p3"
    )

    ap.add_argument("--camera", type=int, default=0)

    # Optional custom output path
    ap.add_argument("--out", default=None)

    args = ap.parse_args()

    person = args.person.strip().lower().replace(" ", "_")

    # Automatically create a separate CSV for each participant
    if args.out:
        out_path = Path(args.out)
    else:
        out_path = Path("collected") / f"{person}_landmarks.csv"

    print(f"\nParticipant: {person}")
    print(f"Saving data to: {out_path}\n")

    signs = config.SIGNS

    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        raise SystemExit("Could not open webcam. Try --camera 1.")

    tracker = HandTracker()

    current = 0
    recording, start_at, frame_no = False, 0.0, 0

    buffer = []
    session_counts = Counter()

    def flush():
        nonlocal buffer

        if buffer:
            append_rows(out_path, buffer)

            print(
                f"Saved {len(buffer)} rows for "
                f"'{signs[current]['key']}' to {out_path}"
            )

            buffer = []

    while True:
        ok, frame = cap.read()

        if not ok:
            break

        frame = cv2.flip(frame, 1)

        results, feats = tracker.process(frame)
        tracker.draw(frame, results)

        now = time.time()
        ready = recording and now >= start_at

        if ready and feats is not None:
            frame_no += 1

            if frame_no % config.RECORD_EVERY_N == 0:
                buffer.append(
                    [person, signs[current]["key"]] + feats.tolist()
                )

                session_counts[signs[current]["key"]] += 1

        # Display information
        img = Image.fromarray(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )

        draw = ImageDraw.Draw(img)

        sign = signs[current]

        urdu_text.draw_text(
            draw, (10, 8),
            f"Person: {person}", 22, (255, 255, 0)
        )

        urdu_text.draw_text(
            draw, (10, 38),
            f"Sign {current + 1}/{len(signs)}: {sign['english']}",
            30, (0, 255, 0)
        )

        urdu_text.draw_text(
            draw, (10, 78),
            sign["urdu"], 34, (0, 255, 0), urdu=True
        )

        if recording and now < start_at:
            status, color = (
                f"GET READY... {start_at - now:.0f}",
                (255, 165, 0)
            )
        elif recording:
            status, color = "RECORDING", (255, 60, 60)
        else:
            status, color = "Paused (SPACE to record)", (200, 200, 200)

        urdu_text.draw_text(
            draw,
            (10, frame.shape[0] - 70),
            status, 26, color
        )

        urdu_text.draw_text(
            draw,
            (10, frame.shape[0] - 36),
            f"Saved: {session_counts[sign['key']]}   "
            f"Hand seen: {feats is not None}",
            20, (255, 255, 255)
        )

        frame = cv2.cvtColor(
            np.array(img), cv2.COLOR_RGB2BGR
        )

        cv2.imshow("SignBridge - data collection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord(" "):
            if recording:
                recording = False
                flush()
            else:
                recording = True
                start_at = time.time() + config.COUNTDOWN_SECONDS
                frame_no = 0

        elif ord("1") <= key <= ord("9") and key - ord("1") < len(signs):

            if recording:
                recording = False
                flush()

            current = key - ord("1")

    flush()

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()

    print("\nSession totals:", dict(session_counts))
    print("Data saved at:", out_path)


if __name__ == "__main__":
    main()
