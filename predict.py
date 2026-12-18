import tensorflow as tf
import numpy as np 

# 1. Loading the trained model
model = tf.keras.models.load_model("models/flower_classifier_model.keras")

# 2. flower Categories
class_names = ["daisy", "dandelion", "rose", "sunflower", "tulip"]

# 3. loading a sample image
image_path = "samples/test_image_02.jpg"
image = tf.keras.utils.load_img(
    image_path,
    target_size=(128,128)
)

# 4. Converting the image to a numerical array
image_array = tf.keras.utils.img_to_array(image)

# 5. Adding batch dimensions
image_array = np.expand_dims(image_array,axis=0)

# 6. Make predictions
predictions = model.predict(image_array)

# 7. Get predicted category
predicted_index = np.argmax(predictions[0])

flower = class_names[predicted_index]
confidence = predictions[0][predicted_index] * 100

print(f"Predicted flower: {flower}")
print(f"Confidence: {confidence:.2f}%")