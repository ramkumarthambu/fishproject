import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from PIL import Image

# --- Configuration ---
BEST_MODEL_NAME = 'best_fish_classifier_vgg16.h5'
IMG_SIZE = (224, 224)
CLASS_NAMES_FILE = 'class_names.npy'

# --- 1. Load Model and Class Names (Caching for efficiency) ---
@st.cache_resource
def load_model_and_classes():
    """Loads the trained Keras model and class names."""
    try:
        model = tf.keras.models.load_model(BEST_MODEL_NAME)
        st.success("Model loaded successfully!")
        
        # Load class names
        if os.path.exists(CLASS_NAMES_FILE):
            class_names = np.load(CLASS_NAMES_FILE, allow_pickle=True).tolist()
        else:
            # Fallback or error if class names are missing
            class_names = ["Category 1", "Category 2", "Unknown"] 
            st.error(f"Class names file '{CLASS_NAMES_FILE}' not found. Using placeholders.")
            
        return model, class_names
    except Exception as e:
        st.error(f"Error loading model or files: {e}")
        return None, None

model, class_names = load_model_and_classes()

# --- 2. Prediction Function ---
def predict_image(img, model, class_names):
    """Preprocesses the image and makes a prediction."""
    
    # Preprocess image
    img = img.resize(IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) # Add batch dimension
    img_array /= 255.0 # Rescale to [0, 1]

    # Predict
    predictions = model.predict(img_array)[0]
    
    # Get top prediction
    max_index = np.argmax(predictions)
    predicted_class = class_names[max_index]
    confidence_score = predictions[max_index] * 100

    return predicted_class, confidence_score, predictions

# --- 3. Streamlit Application Layout ---
st.title("🐟 Multiclass Fish Image Classifier")
st.markdown("Upload an image of a fish and the model will predict its species.")

if model is None:
    st.warning("Cannot run prediction as the model failed to load.")
else:
    uploaded_file = st.file_uploader("Choose a fish image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Display the uploaded image
        img = Image.open(uploaded_file)
        st.image(img, caption='Uploaded Fish Image', use_column_width=True)
        st.write("")
        st.markdown("### Analyzing Image...")

        # Make prediction
        predicted_class, confidence_score, all_predictions = predict_image(img, model, class_names)

        # Display results
        st.success(f"**Prediction:** **{predicted_class}**")
        st.info(f"**Confidence Score:** **{confidence_score:.2f}%**")
        
        st.markdown("---")
        st.markdown("#### Detailed Confidence Scores")
        
        # Display all scores in a DataFrame or list
        scores = {name: f"{score*100:.2f}%" for name, score in zip(class_names, all_predictions)}
        st.json(scores)
        
        # Optional: Display a bar chart
        st.bar_chart(all_predictions)
