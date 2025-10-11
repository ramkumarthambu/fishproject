import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import os

# --- Configuration (must match training script) ---
DATASET_PATH = 'fish_dataset' 
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
BEST_MODEL_NAME = 'best_fish_classifier_vgg16.h5'

# Load Test Data Generator (identical to training script's test_generator setup)
test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    os.path.join(DATASET_PATH, 'test'),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False 
)

class_names = list(test_generator.class_indices.keys())

# --- 1. Load the Model ---
try:
    model = tf.keras.models.load_model(BEST_MODEL_NAME)
    print(f"Successfully loaded model: {BEST_MODEL_NAME}")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# --- 2. Model Evaluation: Get Predictions ---
print("\n--- 2. Generating Predictions ---")
# Predict classes for the test set
Y_pred = model.predict(test_generator, steps=test_generator.samples // BATCH_SIZE + 1)
y_pred_classes = np.argmax(Y_pred, axis=1)

# Get true labels
y_true = test_generator.classes

# Since test_generator had shuffle=False, the order matches, but we need to slice
# the true labels to match the number of predictions if the last batch was partial.
# The number of predictions will match the total number of samples in the generator.
y_true = y_true[:len(y_pred_classes)]

# --- 3. Compute Metrics and Comparison Report ---
print("\n--- 3. Comparison Report (Accuracy, Precision, Recall, F1-Score) ---")
report = classification_report(y_true, y_pred_classes, target_names=class_names, digits=4)
print(report)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred_classes)
print("\n--- Confusion Matrix ---")
print(cm)

# --- 4. Visualization (Training History - requires saving the history objects from the training script) ---
# NOTE: This requires saving the `history_vgg16_ft` object in the training script (e.g., using pickle)
# Since we didn't save history, this is a conceptual placeholder.
def plot_training_history(history, model_name):
    plt.figure(figsize=(12, 4))
    
    # Plot Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title(f'{model_name} Accuracy History')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(f'{model_name} Loss History')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.show()

# # Example of calling the function (if history was saved and loaded)
# # plot_training_history(loaded_history_object, 'VGG16 Fine-Tuned')
