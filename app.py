from pathlib import Path
import streamlit as st
import numpy as np
from PIL import Image, ImageOps, ImageChops
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "digit_cnn.keras"

st.set_page_config(page_title="Handwritten Digit Recognition", page_icon="✍️", layout="centered")
st.title("✍️ Handwritten Digit Recognition")
st.write("Upload an image of a **single handwritten digit (0–9)**. The CNN model will predict the digit.")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

def prepare_image(image):
    """Convert an uploaded digit image into the 28x28 MNIST-style format."""
    img = image.convert("L")
    arr = np.asarray(img)
    # MNIST has a dark background and a bright digit. Invert paper-like images.
    if arr.mean() > 127:
        img = ImageOps.invert(img)

    # Remove faint background noise and crop around the written digit.
    img = img.point(lambda p: 255 if p > 40 else 0)
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)

    # Fit the digit inside a 20x20 box, keeping its proportions.
    img.thumbnail((20, 20), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    x = (28 - img.width) // 2
    y = (28 - img.height) // 2
    canvas.paste(img, (x, y))

    # Slightly smooth the result and normalize.
    return np.asarray(canvas, dtype="float32")[None, ..., None] / 255.0, canvas

if not MODEL_PATH.exists():
    st.warning("The trained model has not been created yet.")
    st.code("python train_model.py", language="bash")
    st.info("Run the command above in the VS Code terminal, then refresh this page.")
    st.stop()

uploaded = st.file_uploader("Choose a digit image", type=["png", "jpg", "jpeg", "bmp"])
st.caption("Tip: write one large digit in dark ink on a plain, light background. Avoid multiple digits.")

if uploaded is not None:
    original = Image.open(uploaded)
    tensor, processed = prepare_image(original)

    left, right = st.columns(2)
    with left:
        st.image(original, caption="Uploaded image", use_container_width=True)
    with right:
        st.image(processed.resize((224, 224)), caption="Image sent to the model (28 × 28)", use_container_width=True)

    if st.button("Predict digit", type="primary"):
        with st.spinner("Analyzing the handwriting..."):
            model = load_model()
            probabilities = model.predict(tensor, verbose=0)[0]
            prediction = int(np.argmax(probabilities))
        st.success(f"Prediction: **{prediction}**")
        st.metric("Model confidence", f"{probabilities[prediction] * 100:.2f}%")
        st.subheader("Prediction probabilities")
        st.bar_chart({str(i): float(probabilities[i]) for i in range(10)})
else:
    st.info("Upload a clear image to begin.")
