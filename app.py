import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
model = tf.keras.models.load_model("models/mobilenet.h5")

# Update class names from your dataset
class_names = [
    'animal fish',
    'animal fish bass',
    'fish sea_food black_sea_sprat',
    'fish sea_food gilt_head_bream',
    'fish sea_food hourse_mackerel',
    'fish sea_food red_mullet',
    'fish sea_food red_sea_bream',
    'fish sea_food sea_bass',
    'fish sea_food shrimp',
    'fish sea_food striped_red_mullet',
    'fish sea_food trout'
]

st.title("🐟 Fish Image Classification")

file = st.file_uploader("Upload Fish Image")

if file:
    img = Image.open(file).resize((224, 224))
    img = np.array(img)/255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)
    index = np.argmax(pred)
    confidence = np.max(pred)

    st.image(file, caption="Uploaded Image")
    st.write(f"### 🐟 Prediction: {class_names[index]}")
    st.write(f"### 📊 Confidence: {confidence:.2f}")
