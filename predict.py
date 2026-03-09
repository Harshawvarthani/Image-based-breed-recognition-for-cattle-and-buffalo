
import tensorflow as tf
import numpy as np
import cv2
import json

model = tf.keras.models.load_model("cattle_model.h5")

with open("classes.json") as f:
    class_names = json.load(f)

image_path = "test.jpg"

img = cv2.imread(image_path)
img = cv2.resize(img,(224,224))
img = img/255.0
img = np.expand_dims(img,axis=0)

prediction = model.predict(img)

breed = class_names[np.argmax(prediction)]
confidence = np.max(prediction)*100

print("Predicted Breed:",breed)
print("Confidence:",confidence)
