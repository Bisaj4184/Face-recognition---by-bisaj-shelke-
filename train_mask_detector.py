"""
Face Mask Detection with CNN (Keras + TensorFlow)
Dataset: CSV with image paths and labels (mask/nomask)
"""

import pandas as pd
import numpy as np
import cv2
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# Load dataset CSV
DATA_PATH = Path("mask_dataset.csv")
df = pd.read_csv(DATA_PATH)

# Parameters
IMG_SIZE = 128
EPOCHS = 5
BATCH_SIZE = 4

# Load and preprocess images
images, labels = [], []
for idx, row in df.iterrows():
    if not os.path.exists(row["image_path"]):
        continue  # skip missing images in dummy dataset
    img = cv2.imread(row["image_path"])
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    images.append(img)
    labels.append(row["label"])

images = np.array(images, dtype="float32") / 255.0
lb = LabelBinarizer()
labels = lb.fit_transform(labels)
labels = to_categorical(labels)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.2, random_state=42)

# Data augmentation
aug = ImageDataGenerator(rotation_range=20, zoom_range=0.15, width_shift_range=0.2,
                         height_shift_range=0.2, shear_range=0.15, horizontal_flip=True, fill_mode="nearest")

# Build CNN model
model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(len(lb.classes_), activation="softmax")
])

model.compile(loss="categorical_crossentropy", optimizer=Adam(1e-3), metrics=["accuracy"])

# Train
if len(images) > 0:
    H = model.fit(aug.flow(X_train, y_train, batch_size=BATCH_SIZE),
                  validation_data=(X_test, y_test),
                  steps_per_epoch=len(X_train)//BATCH_SIZE,
                  epochs=EPOCHS)
    print("Training complete.")

    # Save model
    model.save("mask_detector.h5")
    print("Model saved to mask_detector.h5")
else:
    print("No images found. Please add dataset images at paths listed in mask_dataset.csv")
