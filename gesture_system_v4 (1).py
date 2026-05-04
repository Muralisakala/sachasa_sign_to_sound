"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          REAL-TIME HAND GESTURE RECOGNITION SYSTEM                          ║
║          Sign Language → Text → Speech                                      ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  PHASE 1 — DATA COLLECTION                                                  ║
║    h → HELLO    t → THANK_YOU    y → YES    n → NO    0 → stop             ║
║    r → TRAIN MODEL    q → QUIT                                              ║
║  PHASE 2 — REAL-TIME PREDICTION                                             ║
║    Runs automatically once a model is trained             
║     SaiCharanSakala                                                        ║
╚══════════════════════════════════════════════════════════════════════════════╝

DEPENDENCIES:
    pip install opencv-python mediapipe scikit-learn pyttsx3 pandas
    pip install googletrans==4.0.0rc1 gTTS pygame

EXTENDING:
    • Add more gestures: update GESTURE_KEYS dict below
    • Letter mode (A–Z): add 26 entries with corresponding keys
    • Sentence building: collect predicted words and join them
    • Add more languages: update LANG_CYCLE list and LANG_LABELS dict
"""

import csv
import os
import time
import threading
import pickle
import tempfile
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import pyttsx3
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# ── Multi-language additions ──────────────────────────────────────────────────
try:
    from googletrans import Translator
    _TRANSLATOR_AVAILABLE = True
except ImportError:
    _TRANSLATOR_AVAILABLE = False
    print("[LANG] googletrans not installed — translation disabled. "
          "Run: pip install googletrans==4.0.0rc1")

try:
    from gtts import gTTS
    import pygame
    pygame.mixer.init()
    _GTTS_AVAILABLE = True
except ImportError:
    _GTTS_AVAILABLE = False
    print("[LANG] gTTS / pygame not installed — Kannada TTS will fall back to pyttsx3. "
          "Run: pip install gTTS pygame")

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION  ← Extend your gesture vocabulary here
# ─────────────────────────────────────────────────────────────────────────────

# Map keyboard key → gesture label
# To add more words just add entries here, e.g. "i": "I_LOVE_YOU"
GESTURE_KEYS = {
    "h": "HELLO",
    "t": "THANKYOU",
    "y": "YES",
    "n": "NO",
    # Add more below:
    # "p": "PLEASE",
    # "s": "SORRY",
}

CSV_FILE      = "gesture_data.csv"     # where samples are stored
MODEL_FILE    = "gesture_model.pkl"    # trained classifier + encoder
MIN_SAMPLES   = 30                     # minimum per-class samples to allow training
SAVE_DELAY    = 0.5                    # seconds between auto-saves while recording
SPEECH_COOLDOWN =0.5                # seconds between spoken words
CONFIDENCE_THRESHOLD = 0.60           # minimum confidence to accept a prediction
NUM_LANDMARKS = 21                     # MediaPipe hand landmark count

# ── Language configuration ────────────────────────────────────────────────────
# Press 'l' in the running app to cycle through these languages.
# Add more entries (e.g. "hi" for Hindi) to extend support.
LANG_CYCLE  = ["en", "kn", "hi", "te"]                        # --- UPDATED ---
LANG_LABELS = {"en": "EN", "kn": "KN", "hi": "HI", "te": "TE"}  # --- UPDATED ---

# ─────────────────────────────────────────────────────────────────────────────
#  LANDMARK EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def extract_landmarks(hand_landmarks) -> list:
    """
    Flatten 21 MediaPipe landmarks into a 63-element list:
    [x0, y0, z0, x1, y1, z1, ... x20, y20, z20]

    Coordinates are already normalised (0–1) by MediaPipe relative to the
    image frame, so the feature vector is scale-invariant.

    Args:
        hand_landmarks: mediapipe NormalizedLandmarkList

    Returns:
        list of 63 floats
    """
    features = []
    for lm in hand_landmarks.landmark:
        features.extend([lm.x, lm.y, lm.z])
    return features  # length = NUM_LANDMARKS * 3 = 63


# ─────────────────────────────────────────────────────────────────────────────
#  DATA SAVING
# ─────────────────────────────────────────────────────────────────────────────

def ensure_csv(path: str):
    """Create the CSV with a header row if it does not yet exist."""
    if not os.path.exists(path):
        header = ["label"] + [f"{c}{i}" for i in range(NUM_LANDMARKS)
                              for c in ("x", "y", "z")]
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(header)
        print(f"[CSV] Created → {path}")


def save_sample(path: str, label: str, features: list):
    """
    Append one labelled sample row to the CSV.

    Args:
        path:     CSV file path
        label:    gesture name (e.g. "HELLO")
        features: 63-element landmark list
    """
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow([label] + features)


def count_samples(path: str) -> dict:
    """
    Return a dict {label: count} for every class in the CSV.
    Returns empty dict if file doesn't exist or is empty.
    """
    if not os.path.exists(path):
        return {}
    try:
        df = pd.read_csv(path)
        if df.empty:
            return {}
        return df["label"].value_counts().to_dict()
    except Exception:
        return {}


# ─────────────────────────────────────────────────────────────────────────────
#  TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_model(csv_path: str, model_path: str) -> tuple:
    """
    Load the CSV, train a RandomForestClassifier, save to disk, and return
    (classifier, label_encoder, accuracy_pct).

    The model is wrapped with the LabelEncoder so we can decode predictions
    back to human-readable strings.

    Returns:
        (clf, le, accuracy) on success
        (None, None, 0)     on failure
    """
    if not os.path.exists(csv_path):
        print("[TRAIN] No CSV file found. Collect some samples first.")
        return None, None, 0

    df = pd.read_csv(csv_path)
    if df.empty or "label" not in df.columns:
        print("[TRAIN] CSV is empty or malformed.")
        return None, None, 0

    # Check minimum samples per class
    counts = df["label"].value_counts()
    low = counts[counts < MIN_SAMPLES]
    if not low.empty:
        print(f"[TRAIN] Not enough samples for: {low.to_dict()}  (need {MIN_SAMPLES} each)")

    # Separate features (X) and labels (y)
    X = df.drop(columns=["label"]).values.astype(float)
    y = df["label"].values

    if len(np.unique(y)) < 2:
        print("[TRAIN] Need at least 2 different gestures to train.")
        return None, None, 0

    # Encode string labels → integers
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Split for validation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    # Train Random Forest (fast, robust, good with small datasets)
    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=None,
        random_state=42,
        n_jobs=-1,          # use all CPU cores
    )
    clf.fit(X_train, y_train)

    # Evaluate
    acc = accuracy_score(y_test, clf.predict(X_test))
    print(f"[TRAIN] Accuracy: {acc*100:.1f}%  |  classes: {list(le.classes_)}")

    # Persist model + encoder together
    with open(model_path, "wb") as f:
        pickle.dump({"clf": clf, "le": le}, f)
    print(f"[TRAIN] Model saved → {model_path}")

    return clf, le, acc * 100


def load_model(model_path: str) -> tuple:
    """
    Load a previously saved (clf, le) bundle from disk.

    Returns:
        (clf, le) on success
        (None, None) if file not found
    """
    if not os.path.exists(model_path):
        return None, None
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    print(f"[MODEL] Loaded from {model_path}")
    return bundle["clf"], bundle["le"]


# ─────────────────────────────────────────────────────────────────────────────
#  PREDICTION
# ─────────────────────────────────────────────────────────────────────────────

def predict_gesture(clf, le, features: list) -> tuple:
    """
    Predict the gesture label and its confidence from a feature vector.

    Args:
        clf:      trained RandomForestClassifier
        le:       fitted LabelEncoder
        features: 63-element landmark list

    Returns:
        (label_str, confidence_float)  e.g. ("HELLO", 0.87)
    """
    X = np.array(features).reshape(1, -1)
    proba = clf.predict_proba(X)[0]          # probability for each class
    idx   = int(np.argmax(proba))
    label = le.inverse_transform([idx])[0]
    confidence = float(proba[idx])
    return label, confidence


# ─────────────────────────────────────────────────────────────────────────────
#  TRANSLATION HELPER
# ─────────────────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    --- ADDED ---
    Normalise a raw gesture label before translation / speech.
    Strips underscores, trims whitespace, converts to title-case.
    e.g. "THANK_YOU" → "Thank You"
    """
    return text.replace("_", " ").strip().title()


def translate_word(text: str, dest_lang: str) -> str:
    """
    Translate `text` to `dest_lang` using googletrans.
    Returns the original text unchanged if:
      • dest_lang is "en" (no translation needed)
      • googletrans is not installed
      • the network / API call fails

    Supported dest codes: "kn" (Kannada), "hi" (Hindi), "te" (Telugu).  --- UPDATED ---

    Args:
        text:      English word/phrase (e.g. "HELLO")
        dest_lang: BCP-47 language code (e.g. "hi" for Hindi)

    Returns:
        Translated string, or original text on failure.
    """
    if dest_lang == "en" or not _TRANSLATOR_AVAILABLE:
        return text
    try:
        translator = Translator()
        result = translator.translate(text, src="en", dest=dest_lang)
        translated = result.text
        print(f"[LANG] '{text}' → '{translated}'  (dest={dest_lang})")
        return translated
    except Exception as e:
        print(f"[LANG] Translation failed for '{text}': {e} — using original")
        return text


# ─────────────────────────────────────────────────────────────────────────────
#  SPEECH
# ─────────────────────────────────────────────────────────────────────────────

class SpeechEngine:
    """
    Thin wrapper around pyttsx3 that runs speech in a background thread
    so it never blocks the video loop.

    FIX: pyttsx3 engines are NOT safe to share across threads — calling
    runAndWait() on a single shared instance from multiple threads causes
    it to silently fail after the first call.  The fix is to create a
    fresh engine instance inside each daemon thread so every utterance
    gets its own event-loop context.

    Usage:
        engine = SpeechEngine()
        engine.say("HELLO")
    """

    def __init__(self):
        self._lock       = threading.Lock()   # ensures only one utterance at a time
        self._speaking   = False              # True while a thread is active
        # Probe availability once at startup
        try:
            probe = pyttsx3.init()
            probe.stop()
            self._available = True
            print("[SPEECH] pyttsx3 engine available.")
        except Exception as e:
            print(f"[SPEECH] pyttsx3 unavailable: {e}")
            self._available = False

    def say(self, text: str, lang: str = "en"):
        """
        Speak `text` in a background daemon thread.
        Skipped if a previous utterance is still playing.

        Args:
            text: word/phrase to speak (should already be translated)
            lang: BCP-47 language code — "en" uses pyttsx3;
                  "hi", "kn", "te" use gTTS (requires network) if available,  --- UPDATED ---
                  otherwise falls back to pyttsx3.
        """
        if not self._available:
            return
        # Drop the request if the engine is still busy from the last word
        if self._speaking:
            print(f"[SPEECH] Still speaking — skipped: {text}")
            return

        print(f"[SPEECH] >>> Triggering speech: '{text}'  lang={lang}")

        def _speak():
            self._speaking = True
            try:
                # --- UPDATED --- explicit list: hi, kn, te → gTTS; en → pyttsx3
                if lang in ("hi", "kn", "te") and _GTTS_AVAILABLE:
                    tts = gTTS(text=text, lang=lang, slow=False)
                    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                        tmp_path = tmp.name
                    tts.save(tmp_path)
                    pygame.mixer.music.load(tmp_path)
                    pygame.mixer.music.play()
                    while pygame.mixer.music.get_busy():
                        time.sleep(0.05)
                    os.remove(tmp_path)
                else:
                    # English, or fallback when gTTS absent
                    engine = pyttsx3.init()
                    engine.setProperty("rate", 160)
                    engine.say(text)
                    engine.runAndWait()
                    engine.stop()
            except Exception as e:
                print(f"[SPEECH] Error during speech: {e}")
            finally:
                self._speaking = False

        threading.Thread(target=_speak, daemon=True).start()


# ─────────────────────────────────────────────────────────────────────────────
#  HUD DRAWING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def draw_panel(frame, lines: list, x: int, y: int, w: int, line_h: int = 28,
               bg=(20, 20, 20), alpha: float = 0.55):
    """Draw a semi-transparent text panel on the frame."""
    h_total = len(lines) * line_h + 16
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h_total), bg, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    for i, (text, color, scale) in enumerate(lines):
        cv2.putText(frame, text, (x + 10, y + 20 + i * line_h),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def draw_prediction_banner(frame, label: str, confidence: float):
    """
    --- UPDATED --- Large centred prediction banner at the bottom of the frame.
    Increased font scale, thicker text, taller bar for better visibility.
    """
    h, w = frame.shape[:2]
    text  = f"{label}  ({confidence*100:.0f}%)"
    scale = 2.0          # --- UPDATED --- was 1.4
    thick = 4            # --- UPDATED --- was 3
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)

    # Background bar — taller for bigger font
    bar_h = th + 40      # --- UPDATED --- dynamic height
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (5, 5, 5), -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)  # higher contrast

    # Accent top border
    cv2.line(frame, (0, h - bar_h), (w, h - bar_h), (0, 200, 120), 3)

    tx = (w - tw) // 2
    ty = h - 14
    # Shadow
    cv2.putText(frame, text, (tx + 3, ty + 3),
                cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), thick + 3)
    # Main text — bright white for max contrast
    color = (80, 255, 120) if confidence >= CONFIDENCE_THRESHOLD else (80, 200, 255)
    cv2.putText(frame, text, (tx, ty),
                cv2.FONT_HERSHEY_DUPLEX, scale, color, thick)


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Setup ────────────────────────────────────────────────────────────────
    ensure_csv(CSV_FILE)
    speech  = SpeechEngine()

    # Try loading an existing model
    clf, le = load_model(MODEL_FILE)

    # MediaPipe
    mp_hands   = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_styles  = mp.solutions.drawing_styles
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.65,
        min_tracking_confidence=0.5,
    )

    # Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    WIN_NAME = "Hand Gesture Recognition"
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)

    # State variables
    current_label   = None
    last_save_time  = 0.0
    sample_counts   = count_samples(CSV_FILE)

    SMOOTH_WINDOW   = 8
    pred_buffer     = deque(maxlen=SMOOTH_WINDOW)

    last_prediction = ""
    last_confidence = 0.0
    train_accuracy  = None
    current_lang    = "en"

    print("\n[INFO] Webcam running. Keys:")
    for k, v in GESTURE_KEYS.items():
        print(f"  {k} → record {v}")
    print("  0 → stop recording    r → train    l → toggle language    q → quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Frame grab failed.")
            break

        frame = cv2.flip(frame, 1)   # mirror so it feels natural
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        features       = None
        hand_detected  = False

        # ── Hand detection & landmark drawing ────────────────────────────────
        if results.multi_hand_landmarks:
            hand_lms      = results.multi_hand_landmarks[0]
            hand_detected = True
            features      = extract_landmarks(hand_lms)

            mp_drawing.draw_landmarks(
                frame, hand_lms, mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style(),
            )
        else:
            # Friendly hint when no hand visible
            cv2.putText(frame, "Show your hand to the camera",
                        (20, frame.shape[0] // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (60, 140, 255), 2)

        # ── Auto-save while recording ─────────────────────────────────────────
        now = time.time()
        if current_label and hand_detected and (now - last_save_time) >= SAVE_DELAY:
            save_sample(CSV_FILE, current_label, features)
            sample_counts[current_label] = sample_counts.get(current_label, 0) + 1
            last_save_time = now

        # ── Real-time prediction ───────────────────────────────────────────────
        if clf is not None and hand_detected and features:
            label, conf = predict_gesture(clf, le, features)
            pred_buffer.append((label, conf))
            print(f"[PREDICT] raw={label}  conf={conf:.2f}")  # debug

            # Majority vote over the smoothing window
            if len(pred_buffer) == SMOOTH_WINDOW:
                labels_in_window = [p[0] for p in pred_buffer]
                smoothed_label   = max(set(labels_in_window), key=labels_in_window.count)
                avg_conf         = np.mean([p[1] for p in pred_buffer
                                            if p[0] == smoothed_label])

                print(f"[SMOOTH]  label={smoothed_label}  avg_conf={avg_conf:.2f}")  # debug

                if avg_conf >= CONFIDENCE_THRESHOLD:
                    last_confidence = avg_conf
                    if smoothed_label != last_prediction:
                        print(f"[SPEECH]  NEW gesture detected: {smoothed_label} — triggering speech")
                        cleaned     = clean_text(smoothed_label)          # --- ADDED ---
                        spoken_text = translate_word(cleaned, current_lang)
                        speech.say(spoken_text, lang=current_lang)
                        last_prediction = smoothed_label
                else:
                    # Confidence too low — reset so next confident gesture always speaks
                    if last_prediction != "":
                        print(f"[PREDICT] Confidence dropped — resetting last_prediction")
                    last_prediction = ""
                    last_confidence = 0.0

        elif clf is not None and not hand_detected:
            # No hand visible — reset so next detection always speaks
            if last_prediction != "":
                print("[PREDICT] Hand lost — resetting last_prediction")
            last_prediction = ""
            last_confidence = 0.0
            pred_buffer.clear()  # flush stale buffer
                    

        # ── Key handling ──────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        ch  = chr(key) if key < 128 else ""

        if ch == "q":
            print("[INFO] Quitting.")
            break

        elif ch in GESTURE_KEYS:
            current_label  = GESTURE_KEYS[ch]
            last_save_time = 0.0   # allow immediate first save
            print(f"[REC] Recording → {current_label}")

        elif ch == "0":
            if current_label:
                print(f"[REC] Stopped recording '{current_label}'")
            current_label = None

        elif ch == "r":
            print("[TRAIN] Training model …")
            clf, le, acc = train_model(CSV_FILE, MODEL_FILE)
            if clf is not None:
                train_accuracy = f"{acc:.1f}%"
                pred_buffer.clear()

        elif ch == "l":
            # Cycle to the next language in LANG_CYCLE
            idx = LANG_CYCLE.index(current_lang)
            current_lang = LANG_CYCLE[(idx + 1) % len(LANG_CYCLE)]
            last_prediction = ""   # reset so next gesture speaks in new language
            print(f"[LANG] Language switched to: {current_lang} ({LANG_LABELS[current_lang]})")

        # ── HUD left panel ───────────────────────────────────────────────────
        h_frame, w_frame = frame.shape[:2]

        # Build sample count string
        counts_str = "  ".join(
            [f"{k}:{v}" for k, v in sorted(sample_counts.items())]
        ) or "none yet"

        panel_lines = [
            ("GESTURE RECORDER", (200, 200, 200), 0.55),
            (f"Label : {current_label or 'none'} {'●' if current_label else '○'}",
             (100, 255, 100) if current_label else (180, 180, 180), 0.65),
            (f"Samples: {counts_str}", (200, 220, 255), 0.50),
            (f"Model  : {'READY' if clf else 'not trained'}",
             (100, 255, 160) if clf else (100, 100, 255), 0.55),
            (f"Lang   : {LANG_LABELS.get(current_lang, current_lang)}",
             (255, 200, 80) if current_lang != "en" else (180, 180, 180), 0.55),
        ]
        if train_accuracy:
            panel_lines.append((f"Accuracy: {train_accuracy}", (255, 220, 80), 0.55))

        draw_panel(frame, panel_lines, x=8, y=8, w=310)

        # Keys hint panel (right side)
        key_lines = [("KEYS", (200, 200, 200), 0.50)]
        for k, v in GESTURE_KEYS.items():
            key_lines.append((f"  {k} → {v}", (210, 210, 210), 0.45))
        key_lines += [
            ("  0 → stop", (180, 180, 180), 0.45),
            ("  r → train", (180, 255, 180), 0.45),
            ("  l → language", (255, 200, 80), 0.45),
            ("  q → quit", (255, 180, 180), 0.45),
        ]
        draw_panel(frame, key_lines, x=w_frame - 190, y=8, w=182)

        # Prediction banner (only when model is loaded)
        if clf is not None and last_prediction:
            draw_prediction_banner(frame, last_prediction, last_confidence)
        elif clf is None:
            cv2.putText(frame,
                        "Press 'r' to train after collecting samples",
                        (10, h_frame - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 180, 255), 1)

        cv2.imshow(WIN_NAME, frame)   # --- UPDATED --- use WIN_NAME

    # ── Cleanup ──────────────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("[DONE] Session ended.")


if __name__ == "__main__":
    main()
