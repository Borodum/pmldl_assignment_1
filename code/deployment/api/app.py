from fastapi import FastAPI, UploadFile, File, HTTPException
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import numpy as np
from io import BytesIO
import filetype
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

try:
    model = load_model('/app/models/model.h5')
except Exception as e:
    raise Exception(f"Failed to load model: {str(e)}")

IMAGE_SIZE = 128
IMAGE_CHANNELS = 3

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    logger.info(f"Received file: {file.filename}, content_type: {file.content_type}")
    
    allowed_types = {'image/jpeg', 'image/jpg', 'image/png'}
    contents = await file.read()
    file_type = filetype.guess_mime(contents)
    logger.info(f"Detected file type: {file_type}")
    if file_type not in allowed_types:
        raise HTTPException(status_code=400, detail=f"Invalid file type. Only {', '.join(allowed_types.replace('image/', '') for allowed_types in allowed_types)} are allowed.")
    
    try:
        image = Image.open(BytesIO(contents)).convert('RGB')
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
        image = img_to_array(image)
        image = np.expand_dims(image, axis=0)
        image = image / 255.0
        
        prediction = model.predict(image)
        class_label = "dog" if prediction[0][0] > 0.5 else "cat"  # Adjust based on your model's output
        
        return {"prediction": class_label}
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")