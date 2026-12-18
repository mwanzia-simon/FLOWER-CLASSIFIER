import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# 1.Basic settings
IMAGE_SIZE = (128,128)
BATCH_SIZE = 16
DATASET_PATH = "dataset"

# 2.Loading training images
train_data = keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

# 3.Loading validation images
validation_data = keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

# 4.Get flower names
class_names = train_data.class_names
print(f"Flower Categories: {class_names}")

# 5.Normalize image pixels
normalization = layers.Rescaling(1./255)

# 6. Building a CNN model
model = keras.Sequential([
layers.Input(shape=(128, 128, 3)),
normalization,

layers.Conv2D(32, (3, 3), activation="relu"),
layers.MaxPooling2D(),

layers.Conv2D(64, (3, 3), activation="relu"),
layers.MaxPooling2D(),

layers.Flatten(),

layers.Dense(128, activation="relu"),
layers.Dense(len(class_names), activation="softmax")
])

# 7. Compile the model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 8. Train the model
history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=10
)

# 9. Save the trained model
model.save("models/flower_classifier_model.keras")

print("Model succesifully trained and saved!")








