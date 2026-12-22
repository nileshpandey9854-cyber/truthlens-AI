
# TruthLens AI

Facial Expression Classification using Convolutional Neural Networks.

## Features

- Seven facial-expression categories
- Image dataset preprocessing and inspection
- CNN model training
- Model evaluation
- Single-image prediction
- Live webcam prediction
- Streamlit interface

## Emotion Classes

1. Angry
2. Disgust
3. Fear
4. Happy
5. Sad
6. Surprise
7. Neutral

## Dataset Structure

dataset/archive/
    train/
    test/

Each folder contains seven emotion classes.

## Installation

pip install -r requirements.txt

## Dataset Inspection

python src/preprocessing.py

## Model Training

python src/train.py

## Model Evaluation

python src/evaluate.py

## Image Prediction

python src/predict.py path/to/image.jpg

## Webcam

python app/webcam.py

## Streamlit

streamlit run app/streamlit_app.py

## Disclaimer

The model classifies visible facial expressions.
It cannot reliably determine a person's actual
emotional state.
