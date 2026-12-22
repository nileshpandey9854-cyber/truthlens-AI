
import json
from pathlib import Path

import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models


# ==================================
# PATHS
# ==================================

ROOT_DIR = Path(__file__).resolve().parents[1]

TRAIN_DIR = ROOT_DIR / "dataset" / "archive" / "train"

MODEL_DIR = ROOT_DIR / "models"

GRAPH_DIR = ROOT_DIR / "outputs" / "graphs"

CLASS_PATH = ROOT_DIR / "class_names.json"

MODEL_PATH = MODEL_DIR / "emotion_model.keras"


# ==================================
# SETTINGS
# ==================================

IMG_SIZE = (48, 48)

BATCH_SIZE = 32

EPOCHS = 30

CLASS_NAMES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral"
]

SEED = 42


# ==================================
# CREATE OUTPUT FOLDERS
# ==================================

MODEL_DIR.mkdir(parents=True, exist_ok=True)

GRAPH_DIR.mkdir(parents=True, exist_ok=True)


# ==================================
# LOAD TRAINING DATA
# ==================================

train_ds = tf.keras.utils.image_dataset_from_directory(

    TRAIN_DIR,

    labels="inferred",

    label_mode="int",

    class_names=CLASS_NAMES,

    color_mode="grayscale",

    image_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    validation_split=0.2,

    subset="training",

    seed=SEED

)


# ==================================
# LOAD VALIDATION DATA
# ==================================

val_ds = tf.keras.utils.image_dataset_from_directory(

    TRAIN_DIR,

    labels="inferred",

    label_mode="int",

    class_names=CLASS_NAMES,

    color_mode="grayscale",

    image_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    validation_split=0.2,

    subset="validation",

    seed=SEED

)


# ==================================
# OPTIMIZE DATA PIPELINE
# ==================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(
    buffer_size=AUTOTUNE
)

val_ds = val_ds.prefetch(
    buffer_size=AUTOTUNE
)


# ==================================
# CNN MODEL
# ==================================

model = models.Sequential([

    layers.Input(shape=(48, 48, 1)),

    layers.Rescaling(1.0 / 255),

    layers.Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(
        128,
        activation="relu"
    ),

    layers.Dropout(0.5),

    layers.Dense(
        7,
        activation="softmax"
    )

])


# ==================================
# COMPILE MODEL
# ==================================

model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)


model.summary()


# ==================================
# TRAIN MODEL
# ==================================

history = model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=EPOCHS

)


# ==================================
# SAVE MODEL
# ==================================

model.save(MODEL_PATH)


# ==================================
# SAVE CLASS NAMES
# ==================================

with open(CLASS_PATH, "w") as file:

    json.dump(CLASS_NAMES, file, indent=4)


# ==================================
# ACCURACY GRAPH
# ==================================

plt.figure()

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("TruthLens AI Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend()

plt.savefig(
    GRAPH_DIR / "accuracy.png"
)

plt.close()


# ==================================
# LOSS GRAPH
# ==================================

plt.figure()

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("TruthLens AI Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.savefig(
    GRAPH_DIR / "loss.png"
)

plt.close()


print("\nTraining completed!")

print("Model saved:", MODEL_PATH)
