"""
Backend module for QR scanning and per-QR face verification
(two-step: QR scan -> Face verify)
"""

import pickle
import cv2
import face_recognition
from pyzbar import pyzbar

STORE_PATH = "qr_data_store.pkl"
QR_STORE = {}


# -----------------------------
# Load QR store at startup
# -----------------------------
def load_store():
    global QR_STORE
    try:
        with open(STORE_PATH, "rb") as f:
            data = pickle.load(f)

        if isinstance(data, dict):
            QR_STORE = data
        else:
            QR_STORE = {}

        if not QR_STORE:
            print("⚠️ qr_data_store.pkl is empty. Run encode_qr.py first.")

    except FileNotFoundError:
        print("❌ qr_data_store.pkl not found. Run encode_qr.py first.")
        QR_STORE = {}
    except Exception as e:
        print("❌ Failed to load store:", e)
        QR_STORE = {}


load_store()


# -----------------------------
# QR scanning
# -----------------------------
def scan_qr(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    codes = pyzbar.decode(gray)

    if not codes:
        return None

    return codes[0].data.decode("utf-8")


# -----------------------------
# Face verification (robust)
# -----------------------------
def verify_face(frame, stored_encoding):
    if stored_encoding is None:
        return False

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    locations = face_recognition.face_locations(rgb)

    if not locations:
        return False

    encodings = face_recognition.face_encodings(rgb, locations)

    for live_encoding in encodings:
        distance = face_recognition.face_distance(
            [stored_encoding],
            live_encoding
        )[0]

        # DEBUG (optional, once)
        print("Face distance:", round(distance, 3))

        # 🎯 IDENTITY-SAFE threshold
        if distance < 0.55:
            return True

    return False

# -----------------------------
# Main processing function
# -----------------------------
def process_frame(frame, mode="qr", qr_record=None):
    """
    mode = "qr"   -> scan QR only
    mode = "face" -> verify face using qr_record
    """

    # STEP 1: QR SCAN
    if mode == "qr":
        qr_id = scan_qr(frame)
        if not qr_id:
            return {"qr_ok": False}

        record = QR_STORE.get(qr_id)
        if not record:
            return {"qr_ok": False}

        return {
            "qr_ok": True,
            "qr_id": qr_id,
            "public_message": record.get("public_message", ""),
            "private_message": record.get("private_message", ""),
            "face_encoding": record.get("face_encoding"),
        }

    # STEP 2: FACE VERIFY
    if mode == "face" and qr_record:
        face_ok = verify_face(frame, qr_record.get("face_encoding"))

        return {
            "face_ok": face_ok,
            "private_message": qr_record.get("private_message", "")
            if face_ok else "",
        }

    return {"face_ok": False}
