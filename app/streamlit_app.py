
import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf

from PIL import Image


ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "models" / "emotion_model.keras"

CLASS_PATH = ROOT_DIR / "class_names.json"


st.set_page_config(

    page_title="TruthLens AI",

    page_icon="😊",

    layout="centered"

)


@st.cache_resource
def load_model():

    return tf.keras.models.load_model(
        MODEL_PATH
    )


@st.cache_data
def load_classes():

    with open(CLASS_PATH, "r") as file:

        return json.load(file)


st.title("TruthLens AI")

st.write(
    "Facial Expression Classification using CNN"
)


model = load_model()

class_names = load_classes()


uploaded_file = st.file_uploader(

    "Upload an image",

    type=["jpg", "jpeg", "png"]

)


if uploaded_file is not None:

    image = Image.open(
        uploaded_file
    ).convert("RGB")


    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )


    gray_image = image.convert("L")

    gray_image = gray_image.resize(
        (48, 48)
    )


    image_array = np.array(
        gray_image
    )


    image_array = image_array.reshape(
        1, 48, 48, 1
    )


    if st.button("Predict Expression"):

        predictions = model.predict(
            image_array,
            verbose=0
        )


        class_index = np.argmax(
            predictions[0]
        )

        predicted_label = class_names[class_index]

        confidence = float(
            predictions[0][class_index]
        ) * 100


        st.subheader("Prediction")

        st.success(predicted_label.capitalize())

        st.write(
            f"Model confidence: {confidence:.2f}%"
        )


        st.caption(
            "This is a facial-expression prediction, "
            "not a reliable measurement of a person's actual feelings."
        )
