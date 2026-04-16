from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import cv2
import numpy as np
import mediapipe as mp
from typing import Optional
import base64

# Initialisation de FastAPI
app = FastAPI(
    title="M3AK Sign - API de Traduction Langue des Signes",
    description="API pour détecter et traduire la langue des signes",
    version="1.0.0"
)

# CORS pour permettre la communication avec Flutter
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En développement, à restreindre plus tard
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialisation de MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Configuration du détecteur de mains
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Dictionnaire simple pour tester (à remplacer par un vrai modèle)
SIGN_VOCAB = {
    "0": "bonjour",
    "1": "merci", 
    "2": "aide",
    "3": "urgence",
    "4": "maison",
    "5": "manger"
}

@app.get("/")
async def root():
    """Point d'entrée principal"""
    return {
        "message": "Bienvenue sur M3AK Sign API",
        "status": "online",
        "version": "1.0.0",
        "endpoints": [
            "/health - Vérifier l'état",
            "/test - Tester l'API",
            "/detect_hands - Détecter les mains dans une image"
        ]
    }

@app.get("/health")
async def health_check():
    """Vérifie que l'API fonctionne"""
    return {
        "status": "healthy",
        "mediapipe": "loaded",
        "api": "running"
    }

@app.get("/test")
async def test_endpoint():
    """Endpoint de test simple"""
    return {"message": "L'API fonctionne correctement !"}

@app.post("/detect_hands")
async def detect_hands(file: UploadFile = File(...)):
    """
    Détecte les mains dans une image et retourne les landmarks
    """
    try:
        # Lire l'image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return JSONResponse(
                status_code=400,
                content={"error": "Image invalide"}
            )
        
        # Convertir en RGB pour MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)
        
        # Extraire les landmarks
        landmarks_data = []
        if results.multi_hand_landmarks:
            for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                hand_data = {
                    "hand_index": hand_idx,
                    "landmarks": []
                }
                for lm in hand_landmarks.landmark:
                    hand_data["landmarks"].append({
                        "x": lm.x,
                        "y": lm.y,
                        "z": lm.z
                    })
                landmarks_data.append(hand_data)
        
        return JSONResponse({
            "success": True,
            "hands_detected": len(landmarks_data),
            "landmarks": landmarks_data
        })
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )

@app.post("/predict")
async def predict_sign(file: UploadFile = File(...)):
    """
    Prédit le signe à partir d'une image
    (Version simple pour test)
    """
    try:
        # Pour l'instant, retourne une prédiction factice
        # Plus tard, on intégrera le vrai modèle
        
        return JSONResponse({
            "success": True,
            "sign": "bonjour",
            "confidence": 0.95,
            "translation": "Bonjour !"
        })
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )

@app.on_event("shutdown")
async def shutdown_event():
    """Nettoie les ressources à l'arrêt"""
    hands.close()
    print("👋 API M3AK Sign arrêtée")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )