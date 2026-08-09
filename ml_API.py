from fastapi import FastAPI, Request
import cv2
import numpy as np
import tensorflow as tf
from keras import models
import requests

app = FastAPI()

CAMERA_WIDTH = 160
CAMERA_HEIGHT = 120
CNN_WIDTH = 255
CNN_HEIGHT = 255

# Endpoint for your Laravel App running locally
LARAVEL_API_URL = "http://192.168.254"

print("Loading Bottle Classification CNN Model...")
model = models.load_model("bottle_classification_model.keras")
print("Model loaded successfully!")

@app.post("/predict-image")
async def receive_and_classify(request: Request):
    try:
        # Get query parameters sent by the ESP32 (e.g., /predict-image?student_id=2)
        student_id = request.query_params.get("student_id")
        
        raw_bytes = await request.body()
        expected_size = CAMERA_WIDTH * CAMERA_HEIGHT
        if len(raw_bytes) != expected_size:
            return {"status": "error", "message": "Malformed payload."}

        gray_frame = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((CAMERA_HEIGHT, CAMERA_WIDTH))
        color_frame = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2BGR)
        resized_img = cv2.resize(color_frame, (CNN_WIDTH, CNN_HEIGHT))

        img_tensor = np.expand_dims(resized_img, axis=0)
        img_tensor = img_tensor.astype("float32") / 255.0

        # CNN Inference
        prediction = model.predict(img_tensor, verbose=0)
        confidence = float(np.max(prediction))
        class_index = int(np.argmax(prediction))

        if confidence < 0.60:
            bottle_type = "none"
            label = "No Bottle Detected"
        elif class_index == 1:
            bottle_type = "pet"
            label = "PET Bottle Detected"
        else:
            bottle_type = "contaminated"
            label = "Contaminated Bottle Detected"

        print(f"CNN Result: {label} for Student ID: {student_id}")

        # Send data to Laravel backend if a valid student session exists
        if student_id and bottle_type != "none":
            try:
                laravel_payload = {
                    "student_id": student_id,
                    "bottle_type": bottle_type,
                    "confidence": confidence
                }
                # Pushing the result directly into Laravel
                laravel_response = requests.post(LARAVEL_API_URL, json=laravel_payload, timeout=5)
                print(f"Laravel Server response code: {laravel_response.status_code}")
            except Exception as e:
                print(f"Failed to communicate with Laravel backend: {str(e)}")

        return {
            "status": "success",
            "bottle_type": bottle_type,
            "label": label,
            "confidence": confidence
        }

    except Exception as e:
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)