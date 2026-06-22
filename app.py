import streamlit as st
import numpy as np
import cv2
from PIL import Image
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("mnist_digit_classifier.keras")

st.title("✍️ Handwritten Digit Recognition")

uploaded_file = st.file_uploader(
    "Upload a handwritten digit image (0-9)",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    # Read image
    image = Image.open(uploaded_file).convert("L")

    st.image(image, caption="Uploaded Image", width=200)

    # Convert to numpy array
    img = np.array(image)

    # Resize to MNIST size
    img = cv2.resize(img, (28, 28))

    # Normalize
    img = img.astype("float32") / 255.0

    # Check background color and invert if needed
    if np.mean(img) > 0.5:
        img = 1 - img

    # Show processed image
    st.image(img, caption="Processed 28x28 Image", width=150)

    # Reshape for prediction
    img = img.reshape(1, 784)

    if st.button("Predict"):

        prediction = model.predict(img, verbose=0)

        predicted_digit = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        st.success(f"Predicted Digit: {predicted_digit}")
        st.info(f"Confidence: {confidence:.2f}%")