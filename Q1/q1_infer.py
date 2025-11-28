import os
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import load_model

model = load_model("cat_dog_cnn.h5")

def predict(path):
    img = load_img(path, target_size=(128, 128))
    arr = img_to_array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    prob = model.predict(arr, verbose=0)[0]
    label = "Dog" if prob[1] > prob[0] else "Cat"
    return label, prob

folders = ["test/Cat", "test/Dog"]

for folder in folders:
    print(f"\nTesting folder: {folder}")
    for f in os.listdir(folder):
        path = os.path.join(folder, f)
        label, prob = predict(path)
        print(f"{f} → {label} → {prob}")
