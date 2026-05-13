from fastapi import FastAPI, UploadFile, File
import uvicorn
import numpy as np
import tf_keras as keras
from PIL import Image
import io
import os

from tf_keras.applications.resnet50 import preprocess_input

app = FastAPI()

# 1. القائمة الكاملة والمرتبة لـ 38 فئة
class_names = sorted([
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 
    'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot', 
    'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy', 
    'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy', 
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 
    'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy', 
    'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy', 
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 
    'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 
    'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 
    'Tomato___healthy'
])

# 2. تحميل الموديل
model = keras.models.load_model(
    'RESNET50_PLANT_DISEASE.h5',
    compile=False
)

CONFIDENCE_THRESHOLD = 0.90

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # أ. قراءة الصورة
    content = await file.read()

    img = Image.open(io.BytesIO(content)).convert("RGB")

    img = img.resize((224, 224))
    
    # ب. المعالجة
    img_array = np.array(img)

    img_array = np.expand_dims(img_array, axis=0)

    img_array = preprocess_input(img_array)
    
    # ج. التوقع
    predictions = model.predict(img_array)

    index = np.argmax(predictions[0])

    confidence = float(predictions[0][index])
    
    # د. التحقق من الثقة
    if confidence < CONFIDENCE_THRESHOLD:

        return {
            "status": "error",
            "message": "الصورة غير واضحة أو قد لا تنتمي للنباتات المدعومة."
        }
    
    return {
        "status": "success",
        "disease": class_names[index],
        "confidence": confidence
    }

# =========================================
# MAIN
# =========================================

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 8000))

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port
    )