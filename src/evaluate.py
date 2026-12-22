
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


ROOT_DIR = Path(__file__).resolve().parents[1]

TEST_DIR = ROOT_DIR / "dataset" / "archive" / "test"

MODEL_PATH = ROOT_DIR / "models" / "emotion_model.keras"

CLASS_PATH = ROOT_DIR / "class_names.json"

REPORT_DIR = ROOT_DIR / "outputs" / "reports"

GRAPH_DIR = ROOT_DIR / "outputs" / "graphs"


REPORT_DIR.mkdir(parents=True, exist_ok=True)

GRAPH_DIR.mkdir(parents=True, exist_ok=True)


# LOAD CLASS NAMES

with open(CLASS_PATH, "r") as file:

    class_names = json.load(file)


# LOAD MODEL

model = tf.keras.models.load_model(MODEL_PATH)


# LOAD TEST DATA

test_ds = tf.keras.utils.image_dataset_from_directory(

    TEST_DIR,

    labels="inferred",

    label_mode="int",

    class_names=class_names,

    color_mode="grayscale",

    image_size=(48, 48),

    batch_size=32,

    shuffle=False

)


# EVALUATE MODEL

loss, accuracy = model.evaluate(test_ds)

print("\nTest Loss:", loss)

print("Test Accuracy:", accuracy)


# GET PREDICTIONS

y_true = np.concatenate([
    labels.numpy()
    for images, labels in test_ds
])

predictions = model.predict(test_ds)

y_pred = np.argmax(predictions, axis=1)


# CLASSIFICATION REPORT

report = classification_report(

    y_true,

    y_pred,

    target_names=class_names,

    zero_division=0

)

print("\nClassification Report:")

print(report)


with open(
    REPORT_DIR / "classification_report.txt",
    "w"
) as file:

    file.write(report)


# CONFUSION MATRIX

cm = confusion_matrix(
    y_true,
    y_pred
)

display = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=class_names

)

display.plot(
    xticks_rotation=45
)

plt.title("TruthLens AI Confusion Matrix")

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "confusion_matrix.png"
)

plt.close()


print("\nEvaluation completed!")
