from fastapi import FastAPI, File, UploadFile
import numpy as np
import cv2
import json
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

app = FastAPI(title="API Doenças da Soja")

# ================================
# Caminhos
# ================================

MODEL_PATH = "models/rede_neural_convolucional2.keras"
CLASSES_PATH = "models/classes.json"

# ================================
# Carregar modelo e classes
# ================================

model = load_model(MODEL_PATH)

with open(CLASSES_PATH, "r") as f:
    classes = json.load(f)

IMG_SIZE = 224


# ================================
# Função de preprocessamento
# ================================

def preprocess_image(image_bytes):

    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img = np.array(img)
    img = preprocess_input(img)

    img = np.expand_dims(img, axis=0)

    return img


# ================================
# Rota inicial
# ================================

@app.get("/")
def home():
    return {"status": "API de doenças da soja online"}


# ================================
# Rota de predição
# ================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()

    img = preprocess_image(image_bytes)

    predictions = model.predict(img)[0]

    index = np.argmax(predictions)
    confidence = float(predictions[index])

    disease = classes[str(index)]

    return {
        "doenca": disease,
        "confianca": confidence,
        "probabilidades": {
            classes[str(i)]: float(predictions[i])
            for i in range(len(predictions))
        }
    }