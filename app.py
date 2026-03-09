
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json

model = tf.keras.models.load_model("cattle_model.h5")

with open("classes.json") as f:
    class_names = json.load(f)

st.title("Cattle & Buffalo Breed Recognition (Supports Many Breeds)")

uploaded_file = st.file_uploader("Upload Image", type=["jpg","jpeg","png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image")

    img = image.resize((224,224))
    img = np.array(img)/255.0
    img = np.expand_dims(img,axis=0)

    prediction = model.predict(img)

    breed = class_names[np.argmax(prediction)]
    confidence = np.max(prediction)*100

    st.success("Predicted Breed: " + breed)
    st.write("Confidence:", round(confidence,2), "%")
