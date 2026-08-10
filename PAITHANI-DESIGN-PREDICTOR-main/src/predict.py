import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import load_img, img_to_array

MODEL_PATH = "models/paithani_model.keras"
CLASS_NAMES_PATH = "models/class_names.json"
IMAGE_PATH = "sample.jpeg"

IMG_HEIGHT = 224
IMG_WIDTH = 224

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

class_names = {int(k): v for k, v in class_names.items()}

img = load_img(IMAGE_PATH, target_size=(IMG_HEIGHT, IMG_WIDTH))
img_array = img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

predictions = model.predict(img_array)
predicted_index = np.argmax(predictions[0])
predicted_class = class_names[predicted_index]
confidence = float(np.max(predictions[0])) * 100

print("Predicted Class:", predicted_class)
print("Confidence: {:.2f}%".format(confidence))