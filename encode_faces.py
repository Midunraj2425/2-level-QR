import os
import pickle

import face_recognition
import numpy as np
from PIL import Image, UnidentifiedImageError

KNOWN_ENCODINGS = []
KNOWN_NAMES = []

BASE_DIR = "authorized_faces"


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


def main():
    if not os.path.isdir(BASE_DIR):
        print(f"❌ Base folder not found: {BASE_DIR}")
        return

    for person in os.listdir(BASE_DIR):
        person_dir = os.path.join(BASE_DIR, person)
        if not os.path.isdir(person_dir):
            continue

        for img_name in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_name)

            if not is_valid_image(img_path):
                print(f"⚠️  Skipped invalid/corrupt image: {img_path}")
                continue

            try:
                image = load_image_rgb(img_path)
                encodings = face_recognition.face_encodings(image)

                if not encodings:
                    print(f"⚠️  No face found: {img_path}")
                    continue

                KNOWN_ENCODINGS.append(encodings[0])
                KNOWN_NAMES.append(person)
                print(f"✅ Encoded: {img_path}")
            except Exception as exc:
                print(f"❌ Failed to process {img_path}: {exc}")

    with open("face_encodings.pkl", "wb") as f:
        pickle.dump((KNOWN_ENCODINGS, KNOWN_NAMES), f)

    if KNOWN_ENCODINGS:
        print("✅ Authorized face encodings saved")
    else:
        print("⚠️  No valid face encodings were found. Saved empty dataset.")


if __name__ == "__main__":
    main()
