import streamlit as st
import requests
from PIL import Image
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.title("Cat vs Dog Classifier")
st.write("Upload an image of a cat or dog to classify it.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)
        logger.info(f"Uploaded file: {uploaded_file.name}, type: {uploaded_file.type}, size: {uploaded_file.size} bytes")
    except Exception as e:
        st.error(f"Error opening image: {str(e)}")
        logger.error(f"Error opening image: {str(e)}")
        st.stop()
    
    if st.button("Predict"):
        uploaded_file.seek(0)
        files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
        
        max_retries = 5
        retry_delay = 2
        for attempt in range(max_retries):
            try:
                response = requests.post("http://api:8000/predict", files=files, timeout=10)
                response.raise_for_status()
                prediction = response.json().get("prediction", "Unknown")
                st.success(f"Prediction: {prediction}")
                logger.info(f"Successful prediction: {prediction}")
                break
            except requests.exceptions.RequestException as e:
                if attempt < max_retries - 1:
                    st.warning(f"Retrying connection to API ({attempt + 1}/{max_retries})...")
                    logger.warning(f"Retry {attempt + 1}/{max_retries}: {str(e)}")
                    time.sleep(retry_delay)
                    uploaded_file.seek(0)
                else:
                    st.error(f"Error connecting to the API after {max_retries} attempts: {e}")
                    logger.error(f"Failed after {max_retries} attempts: {str(e)}")