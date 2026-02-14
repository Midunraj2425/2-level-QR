import os
import streamlit as st
import cv2
import numpy as np
from backend import process_frame

st.set_page_config(page_title="2-Level QR Security", layout="centered")
st.title("🔐 2-Level QR Security System")

# -----------------------------
# Session state
# -----------------------------
if "qr_done" not in st.session_state:
    st.session_state.qr_done = False

if "qr_record" not in st.session_state:
    st.session_state.qr_record = None

if "face_done" not in st.session_state:
    st.session_state.face_done = False


# =============================
# STEP 1: SCAN QR
# =============================
st.header("📷 Step 1: Scan QR Code")
st.caption("Show only the QR code")

qr_input = st.camera_input("Scan QR")

if qr_input and not st.session_state.qr_done:
    img = np.frombuffer(qr_input.read(), np.uint8)
    frame = cv2.imdecode(img, cv2.IMREAD_COLOR)

    result = process_frame(frame, mode="qr")

    if result.get("qr_ok"):
        st.session_state.qr_done = True
        st.session_state.qr_record = result
        st.success("✅ QR verified")
    else:
        st.error("❌ QR not detected or invalid")


# Show public message + QR download
if st.session_state.qr_done:
    st.markdown("### 🔓 Public Message")
    st.info(st.session_state.qr_record["public_message"] or "(none)")

    st.markdown("### 📦 Your QR Code")
    qr_id = st.session_state.qr_record["qr_id"]
    qr_filename = f"qr_{qr_id}.png"

    if os.path.exists(qr_filename):
        st.image(qr_filename, caption="Scan or Share this QR", width=220)

        with open(qr_filename, "rb") as f:
            st.download_button(
                label="⬇️ Download QR",
                data=f,
                file_name=qr_filename,
                mime="image/png"
            )
    else:
        st.warning("QR file not found in project folder.")


# =============================
# STEP 2: VERIFY FACE
# =============================
if st.session_state.qr_done:
    st.header("🧑 Step 2: Verify Face")
    st.caption("Position your face clearly")

    face_input = st.camera_input("Verify Face")

    if face_input and not st.session_state.face_done:
        img = np.frombuffer(face_input.read(), np.uint8)
        frame = cv2.imdecode(img, cv2.IMREAD_COLOR)

        result = process_frame(
            frame,
            mode="face",
            qr_record=st.session_state.qr_record,
        )

        st.session_state.face_done = True

        if result.get("face_ok"):
            st.success("✅ Face authorized")
            st.markdown("### 🔐 Private Message")
            st.success(result.get("private_message") or "(none)")
            st.success("ACCESS GRANTED")
        else:
            st.error("❌ Face not authorized")
            st.error("ACCESS DENIED")


# =============================
# RESET
# =============================
st.divider()
if st.button("🔄 Scan New QR"):
    st.session_state.clear()
    st.stop()
