import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import os

# Load the trained model
model = load_model("model/emotion_model.h5")

# Test data directory
test_dir = "dataset/fer2013/test"

# Image parameters (same as training)
img_size = 48
batch_size = 64

# Data generator for test data
test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(img_size, img_size),
    color_mode="grayscale",
    batch_size=batch_size,
    class_mode="categorical",
    shuffle=False  # Important for evaluation
)

# Evaluate the model
print("Evaluating model on test data...")
loss, accuracy = model.evaluate(test_generator, verbose=1)
print(f"\nOverall Test Accuracy: {accuracy:.4f}")
print(f"Overall Test Loss: {loss:.4f}")

# Get predictions
predictions = model.predict(test_generator, verbose=1)
predicted_classes = np.argmax(predictions, axis=1)

# True labels
true_classes = test_generator.classes

# Class labels
class_labels = list(test_generator.class_indices.keys())
print(f"\nClass labels: {test_generator.class_indices}")

# Calculate accuracy per class
from sklearn.metrics import classification_report, confusion_matrix

print("\nClassification Report:")
print(classification_report(true_classes, predicted_classes, target_names=class_labels))

print("\nConfusion Matrix:")
cm = confusion_matrix(true_classes, predicted_classes)
print(cm)

# Per-class accuracy
per_class_accuracy = cm.diagonal() / cm.sum(axis=1)
for i, acc in enumerate(per_class_accuracy):
    print(f"{class_labels[i]} accuracy: {acc:.4f}")
