import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os

MODEL_PATH = "cat_dog_cnn.h5"
TEST_DIR = "test"
IMG_SIZE = (128, 128)

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

classes = ["Cat", "Dog"]

print("\nRunning Predictions...\n")

# Loop inside /test/Cat and /test/Dog
for folder in ["Cat", "Dog"]:
    folder_path = os.path.join(TEST_DIR, folder)

    for filename in os.listdir(folder_path):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        path = os.path.join(folder_path, filename)

        img = load_img(path, target_size=IMG_SIZE)
        arr = img_to_array(img) / 255.0
        arr = np.expand_dims(arr, axis=0)

        pred = model.predict(arr, verbose=0)[0]
        label = classes[np.argmax(pred)]
        confidence = float(pred[np.argmax(pred)]) * 100

        print(f"{folder}/{filename}: {label} ({confidence:.2f}%)")
