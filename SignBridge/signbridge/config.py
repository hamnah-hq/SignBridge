"""Central settings for the whole project. Edit SIGNS to match the signs your group chose."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "landmarks.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FONT_DIR = ROOT / "assets" / "fonts"


SIGNS = [
    {"key": "hello",     "english": "Hello",     "urdu": "السلام علیکم"},
    {"key": "thank_you", "english": "Thank you", "urdu": "شکریہ"},
    {"key": "yes",       "english": "Yes",       "urdu": "ہاں"},
    {"key": "no",        "english": "No",        "urdu": "نہیں"},
    {"key": "help",      "english": "Help",      "urdu": "مدد"},
    {"key": "water",     "english": "Water",     "urdu": "پانی"},
]

# MediaPipe hand tracking settings
MAX_HANDS = 2
MIN_DETECTION_CONFIDENCE = 0.6
MIN_TRACKING_CONFIDENCE = 0.5

# Data collection: save every Nth frame in which a hand is detected
# (consecutive frames are almost identical, so saving all of them adds little).
RECORD_EVERY_N = 3
COUNTDOWN_SECONDS = 2

RANDOM_SEED = 42


def sign_lookup():
    return {s["key"]: s for s in SIGNS}
