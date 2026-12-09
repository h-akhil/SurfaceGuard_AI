import io
import pickle
import time

import cv2
import numpy as np
from PIL import Image
import streamlit as st

from inference import CHECKPOINT, CLASSES, HW, load_model, predict

st.set_page_config(page_title="Industrial Surface Defect Detection", layout="wide")

@st.cache_resource
def get_model():
    return load_model()

st.title("Industrial Surface Defect Detection")
st.caption("EfficientNet-B0 U-Net · Four defect masks · CPU inference")
st.caption("Portfolio demo, not a production inspection system. Best suited to images like the training data.")

if not CHECKPOINT.is_file():
    st.info("Setup needed: add effnetb0_unet.pth beside app.py. See the README.")
    st.stop()

upload = st.file_uploader("Upload an industrial surface image", type=["png", "jpg", "jpeg"])
if upload is None:
    st.stop()

data = upload.getvalue()
try:
    with Image.open(io.BytesIO(data)) as header:
        if header.format not in {"PNG", "JPEG"} or header.width * header.height > 10_000_000:
            raise ValueError("Unsupported format or size.")
    gray = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("Invalid image.")
except (OSError, ValueError, cv2.error, Image.DecompressionBombError):
    st.error("Choose a valid PNG or JPEG under 10 megapixels.")
    st.stop()

if gray.shape != HW:
    st.caption("The model resizes input to 800 × 128 pixels; other aspect ratios may distort defects.")

try:
    with st.spinner("Running segmentation…"):
        model = get_model()
        start = time.perf_counter()
        base, masks = predict(model, gray)
        elapsed = time.perf_counter() - start
except (OSError, RuntimeError, ValueError, KeyError, EOFError, pickle.UnpicklingError):
    st.error("Inference could not run. Check that effnetb0_unet.pth is the correct saved checkpoint.")
    st.stop()

colors = np.array([[240, 80, 73], [52, 185, 245], [240, 190, 48], [85, 210, 132]])
overlay = np.repeat(base[..., None], 3, axis=-1).astype(np.float32)
for color, mask in zip(colors, masks):
    selected = mask.astype(bool)
    overlay[selected] = overlay[selected] * 0.45 + color * 0.55

left, right = st.columns(2)
left.image(base, caption="Model input")
right.image(overlay.astype(np.uint8), caption="Predicted defect overlay")
st.caption(f"Inference: {elapsed:.2f} s · Masks can overlap.")

columns = st.columns(4)
for col, label, mask in zip(columns, CLASSES, masks):
    col.metric(label, f"{100 * mask.mean():.2f}%")
    col.image(mask * 255)
    buffer = io.BytesIO()
    Image.fromarray(mask * 255).save(buffer, format="PNG")
    col.download_button("Download mask", buffer.getvalue(), f"{label}.png", "image/png", on_click="ignore")
