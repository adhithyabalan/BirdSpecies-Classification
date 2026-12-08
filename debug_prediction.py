import tensorflow as tf
import numpy as np
from pathlib import Path

# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best_transfer_model.keras"
TEST_DIR = BASE_DIR / "dataset" / "archive (9)" / "test"

IMG_SIZE = (224, 224)


# ==========================================
# LOAD MODEL
# ==========================================

print("Loading model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")


# ==========================================
# LOAD TEST DATA
# ==========================================

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=1,
    shuffle=False
)

class_names = test_ds.class_names

print("\nClasses:")
print(class_names)


# ==========================================
# TEST FIRST 20 IMAGES
# ==========================================

print("\n========================================")
print("TESTING MODEL PREDICTIONS")
print("========================================")

count = 0

for images, labels in test_ds:

    predictions = model.predict(images, verbose=0)[0]

    predicted_index = np.argmax(predictions)
    actual_index = labels[0].numpy()

    predicted_name = class_names[predicted_index]
    actual_name = class_names[actual_index]

    confidence = predictions[predicted_index] * 100

    print(
        f"Actual: {actual_name:30} | "
        f"Predicted: {predicted_name:30} | "
        f"Confidence: {confidence:.2f}%"
    )

    count += 1

    if count == 20:
        break

print("\n========================================")
print("DEBUG TEST FINISHED")
print("========================================")