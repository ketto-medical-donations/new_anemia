import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.title("🍕 Pizza vs 🥩 Steak Classifier")
st.write("Upload an image of **pizza** or **steak**, and the model will classify it.")

# ------------------------------
# Load Keras Model
# ------------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("model_1.keras")
    return model

model = load_model()

# ------------------------------
# Preprocessing Function
# ------------------------------
def preprocess_image(img):
    img = img.resize((224, 224))  # change if your model uses a different size
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)  # model expects batch
    return img

# ------------------------------
# File Uploader
# ------------------------------
uploaded_file = st.file_uploader("Upload pizza or steak image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    processed = preprocess_image(img)

    # Predict
    prediction = model.predict(processed)[0][0]

    # ------------------------------
    # For Binary Classification:
    # Model output near 0 → Class 0
    # Model output near 1 → Class 1
    # ------------------------------

    if prediction >= 0.5:
        label = "🟢 STEAK"
        confidence = prediction * 100
    else:
        label = "🟠 PIZZA"
        confidence = (1 - prediction) * 100

    st.subheader(f"Prediction: **{label}**")
    st.write(f"Confidence: **{confidence:.2f}%**")
