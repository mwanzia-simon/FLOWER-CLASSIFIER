import tensorflow as tf
import numpy as np 

# 1. Loading the trained model
model = tf.keras.models.load_model("models/flower_classifier_model.keras")

# 2. flower Categories
class_names = ["daisy", "dandelion", "rose", "sunflower", "tulip"]