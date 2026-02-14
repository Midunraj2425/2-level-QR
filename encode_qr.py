import os
import pickle
import uuid

import face_recognition
import numpy as np
import qrcode
from PIL import Image, UnidentifiedImageError

STORE_PATH = "qr_data_store.pkl"


def is_valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def load_image_rgb(path):
    with Image.open(path) as img:
        return np.array(img.convert("RGB"))


def load_store():
    if not os.path.exists(STORE_PATH):
        return {}
    try:
        with open(STORE_PATH, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict):
            return data
        return {}
    except Exception:
        return {}


def save_store(data):
    with open(STORE_PATH, "wb") as f:
        pickle.dump(data, f)


def prompt_input(prompt_text):
    value = input(prompt_text).strip()
    return value


def create_qr(qr_id, out_path):
    qr_img = qrcode.make(qr_id)
    qr_img.save(out_path)


def main():
    print("=== QR Encoding (One-Time) ===")
    public_msg = prompt_input("Public message: ")
    private_msg = prompt_input("Private message: ")
    img_path = prompt_input("Face image path (jpg/png): ")

    if not public_msg:
        print("❌ Public message is required.")
        return
    if not private_msg:
        print("❌ Private message is required.")
        return
    if not img_path or not os.path.exists(img_path):
        print("❌ Face image file not found.")
        return
    if not is_valid_image(img_path):
        print("❌ Invalid or corrupted image.")
        return

    try:
        image = load_image_rgb(img_path)
        encodings = face_recognition.face_encodings(image)
        if not encodings:
            print("❌ No face detected in the selected image.")
            return
        face_encoding = encodings[0]
    except Exception as exc:
        print(f"❌ Failed to process image: {exc}")
        return

    qr_id = str(uuid.uuid4())
    store = load_store()
    store[qr_id] = {
        "public_message": public_msg,
        "private_message": private_msg,
        "face_encoding": face_encoding,
    }
    save_store(store)

    out_path = f"qr_{qr_id}.png"
    create_qr(qr_id, out_path)

    print("✅ QR created and data stored.")
    print(f"QR_ID: {qr_id}")
    print(f"Saved QR image: {out_path}")


if __name__ == "__main__":
    main()
