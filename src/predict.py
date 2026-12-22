
import json
import sys

from pathlib import Path

import numpy as np
import tensorflow as tf

from PIL import Image


ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "models" / "emotion_model.keras"

CLASS_PATH = ROOT_DIR / "class_names.json"


def predict_image(image_path):

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    with open(CLASS_PATH, "r") as file:

        class_names = json.load(file)


    image = Image.open(image_path)

    image = image.convert("L")

    image = image.resize((48, 48))

    image_array = np.array(image)

    image_array = image_array.reshape(
        1, 48, 48, 1
    )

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

    print("\nPredicted expression:", predicted_label)

    print("Model confidence:", round(confidence, 2), "%")


if __name__ == "__main__":

    if len(sys.argv) < 2:

        print("Usage: python src/predict.py image_path")

    else:

        predict_image(sys.argv[1])
