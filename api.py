# --- run with: uvicorn api:app --reload ---
import os
import re
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ---------- Request schema ----------
class TextRequest(BaseModel):
    text: str

# ---------- FastAPI app ----------
app = FastAPI(
    title="Fake News Detection API",
    description="Predict Fake / Original using a fine-tuned Indic-BERT model",
    version="1.0.0",
)

# ---------- Globals ----------
model = None
tokenizer = None

def preprocess_text(text: str) -> str:
    """Clean input text."""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# ---------- Load model & tokenizer at startup ----------
@app.on_event("startup")
def load_models():
    global model, tokenizer
    model_dir = "./saved_model"   # folder where you ran save_pretrained
    try:
        print(f"Loading model and tokenizer from {model_dir}")
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        model.eval()
        print("✅ Model and tokenizer loaded successfully.")
    except Exception as e:
        print(f"❌ Failed to load model/tokenizer: {e}")

@app.get("/", tags=["Health Check"])
def health_check():
    return {
        "status": "API running",
        "model_loaded": model is not None,
        "tokenizer_loaded": tokenizer is not None,
    }

@app.post("/predict/", tags=["Prediction"])
def predict(request: TextRequest):
    if model is None or tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="Model or tokenizer not loaded. Check server logs."
        )

    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    try:
        cleaned = preprocess_text(request.text)
        inputs = tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            padding=True
        )

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]

        pred_idx = int(np.argmax(probs))
        confidence = float(np.max(probs))
        label = "Original" if pred_idx == 1 else "Fake"

        return {
            "text": request.text,
            "prediction": label,
            "confidence": confidence,
            "probabilities": {
                "fake": float(probs[0]),
                "original": float(probs[1]),
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {e}")

# ---------- To run directly ----------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
