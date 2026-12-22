
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf


ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "models" / "emotion_model.keras"

CLASS_PATH = ROOT_DIR / "class_names.json"


# LOAD MODEL

model = tf.keras.models.load_model(
    MODEL_PATH
)


# LOAD CLASS NAMES

with open(CLASS_PATH, "r") as file:

    class_names = json.load(file)


# LOAD FACE DETECTOR

cascade_path = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

face_cascade = cv2.CascadeClassifier(
    cascade_path
)


# START WEBCAM

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    raise RuntimeError("Cannot open webcam")


while True:

    ret, frame = cap.read()

    if not ret:
        break


    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )


    faces = face_cascade.detectMultiScale(

        gray,

        scaleFactor=1.1,

        minNeighbors=5,

        minSize=(30, 30)

    )


    for (x, y, w, h) in faces:

        face = gray[
            y:y + h,
            x:x + w
        ]


        face = cv2.resize(
            face,
            (48, 48)
        )


        face = face.astype(
            "float32"
        )

        face = face.reshape(
            1, 48, 48, 1
        )


        predictions = model.predict(
            face,
            verbose=0
        )


        class_index = np.argmax(
            predictions[0]
        )

        emotion = class_names[class_index]

        confidence = predictions[0][class_index] * 100


        cv2.rectangle(

            frame,

            (x, y),

            (x + w, y + h),

            (0, 255, 0),

            2

        )


        cv2.putText(

            frame,

            f"{emotion}: {confidence:.1f}%",

            (x, y - 10),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (0, 255, 0),

            2

        )


    cv2.imshow(
        "TruthLens AI - Webcam",
        frame
    )


    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


cap.release()

cv2.destroyAllWindows()
