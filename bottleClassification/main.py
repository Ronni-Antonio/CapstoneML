import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from keras import layers, models
import cv2

"""
# Loading dataset
train_ds = keras.utils.image_dataset_from_directory(
    directory="dataset/train",
    labels="inferred",
    label_mode="categorical",
    batch_size=32,
    image_size=(255, 255),
)

test_ds = keras.utils.image_dataset_from_directory(
    directory="dataset/test",
    labels="inferred",
    label_mode="categorical",
    batch_size=32,
    image_size=(255, 255),
)

# Normalization
def process (image, label):
    image = tf.cast(image/ 255, tf.float32)
    return image, label

train_ds = train_ds.map(process)
test_ds = test_ds.map(process)


# Building the model
model = models.Sequential([
    layers.Input(shape=(255, 255, 3)),
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(2, activation="softmax")
])
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(train_ds, epochs=10, validation_data=test_ds)

loss, accuracy = model.evaluate(test_ds)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

model.save("bottle_classification_model.keras")

"""
model = models.load_model("bottle_classification_model.keras")


# Testing the model on camera
cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    img = cv2.resize(frame, (255, 255))
    img = np.expand_dims(img, axis=0)
    img = img.astype("float32") / 255.0
    prediction = model.predict(img, verbose=0)
    confidence = np.max(prediction)
    class_index = np.argmax(prediction)

    if confidence < 0.60:
        label = "No Bottle Detected"
    elif class_index == 1:
        label = "PET Bottle Detected"
    else:
        label = "Contaminated Bottle Detected"

    cv2.putText(frame, label, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, 
                (0, 255, 0), 2)
    cv2.imshow("Bottle Classification", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

