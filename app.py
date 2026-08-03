"""Consent-based Smart Retail AI capstone MVP."""
import io
import json
import os
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import cv2
import joblib
import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)
DATABASE = BASE_DIR / "retail.db"
API_KEY = os.getenv("DEMO_API_KEY", "retail-demo-key")
FACE_MODEL = MODEL_DIR / "lbph_faces.yml"
FACE_LABELS = MODEL_DIR / "face_labels.json"
SENTIMENT_FILE = MODEL_DIR / "sentiment.joblib"
CHATBOT_FILE = MODEL_DIR / "chatbot.joblib"


class TextRequest(BaseModel):
    text: str = Field(min_length=2, max_length=1000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)


def connection() -> sqlite3.Connection:
    db = sqlite3.connect(DATABASE)
    db.row_factory = sqlite3.Row
    return db


def init_database() -> None:
    with connection() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS visits (
            id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT,
            recognised INTEGER NOT NULL, created_at TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL,
            sentiment TEXT NOT NULL, confidence REAL NOT NULL, created_at TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS chat_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, message TEXT NOT NULL,
            intent TEXT NOT NULL, created_at TEXT NOT NULL)""")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")


def ensure_sentiment_model() -> tuple[TfidfVectorizer, LogisticRegression]:
    if SENTIMENT_FILE.exists():
        return joblib.load(SENTIMENT_FILE)
    examples = [
        ("excellent quality and fast delivery", "positive"), ("love this product", "positive"),
        ("friendly staff and clean store", "positive"), ("very disappointed with the item", "negative"),
        ("bad quality and late delivery", "negative"), ("the service was terrible", "negative"),
        ("the product is okay", "neutral"), ("average experience", "neutral"),
        ("it arrived today", "neutral")]
    texts, labels = zip(*examples)
    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))
    classifier = LogisticRegression(max_iter=1000, random_state=42).fit(vectorizer.fit_transform(texts), labels)
    joblib.dump((vectorizer, classifier), SENTIMENT_FILE)
    return vectorizer, classifier


def ensure_chatbot_model() -> tuple[TfidfVectorizer, LogisticRegression, dict]:
    intents = json.loads((DATA_DIR / "intents.json").read_text(encoding="utf-8"))["intents"]
    lookup = {item["tag"]: item["responses"][0] for item in intents}
    if CHATBOT_FILE.exists():
        vectorizer, classifier = joblib.load(CHATBOT_FILE)
        return vectorizer, classifier, lookup
    texts = [pattern for item in intents for pattern in item["patterns"]]
    labels = [item["tag"] for item in intents for _ in item["patterns"]]
    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
    classifier = LogisticRegression(max_iter=1000, random_state=42).fit(vectorizer.fit_transform(texts), labels)
    joblib.dump((vectorizer, classifier), CHATBOT_FILE)
    return vectorizer, classifier, lookup


SENTIMENT_VECTORIZER, SENTIMENT_MODEL = ensure_sentiment_model()
CHAT_VECTORIZER, CHAT_MODEL, CHAT_RESPONSES = ensure_chatbot_model()
CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def image_bytes_to_bgr(content: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(content)).convert("RGB")
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def face_crop(content: bytes) -> np.ndarray:
    bgr = image_bytes_to_bgr(content)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(70, 70))
    if len(faces) == 0:
        raise HTTPException(status_code=422, detail="No clear face found. Use a front-facing, well-lit image.")
    x, y, width, height = max(faces, key=lambda item: item[2] * item[3])
    return cv2.resize(gray[y:y + height, x:x + width], (200, 200))


def save_face_model(customer_id: str, face: np.ndarray) -> None:
    labels = json.loads(FACE_LABELS.read_text()) if FACE_LABELS.exists() else {}
    labels[str(max([int(value) for value in labels.values()], default=0) + 1)] = customer_id
    images, ids = [face], [int(next(key for key, value in labels.items() if value == customer_id))]
    # Rebuild from saved samples so new enrollments keep previous customers.
    samples = MODEL_DIR / "face_samples"
    samples.mkdir(exist_ok=True)
    cv2.imwrite(str(samples / f"{customer_id}.jpg"), face)
    images, ids = [], []
    for label, stored_id in labels.items():
        saved = cv2.imread(str(samples / f"{stored_id}.jpg"), cv2.IMREAD_GRAYSCALE)
        if saved is not None:
            images.append(saved)
            ids.append(int(label))
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(images, np.array(ids))
    recognizer.write(str(FACE_MODEL))
    FACE_LABELS.write_text(json.dumps(labels), encoding="utf-8")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_database()
    yield


app = FastAPI(title="Smart Retail & Customer Intelligence API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "time": now()}


@app.post("/analyze-sentiment", dependencies=[Depends(require_api_key)])
def analyze_sentiment(request: TextRequest) -> dict:
    probabilities = SENTIMENT_MODEL.predict_proba(SENTIMENT_VECTORIZER.transform([request.text]))[0]
    label = SENTIMENT_MODEL.classes_[int(np.argmax(probabilities))]
    confidence = float(np.max(probabilities))
    with connection() as db:
        db.execute("INSERT INTO feedback(text, sentiment, confidence, created_at) VALUES (?, ?, ?, ?)",
                   (request.text, label, confidence, now()))
    return {"sentiment": label, "confidence": round(confidence, 3)}


@app.post("/chatbot", dependencies=[Depends(require_api_key)])
def chatbot(request: ChatRequest) -> dict:
    probabilities = CHAT_MODEL.predict_proba(CHAT_VECTORIZER.transform([request.message]))[0]
    intent = CHAT_MODEL.classes_[int(np.argmax(probabilities))]
    confidence = float(np.max(probabilities))
    reply = CHAT_RESPONSES[intent] if confidence >= 0.30 else "I can help with store hours, returns, and order status."
    with connection() as db:
        db.execute("INSERT INTO chat_logs(message, intent, created_at) VALUES (?, ?, ?)", (request.message, intent, now()))
    return {"intent": intent, "confidence": round(confidence, 3), "reply": reply}


@app.post("/enroll-face", dependencies=[Depends(require_api_key)])
async def enroll_face(customer_id: Annotated[str, Form(min_length=2, max_length=50)], image: UploadFile = File(...)) -> dict:
    """Demo-only enrollment. Obtain explicit customer consent before calling this endpoint."""
    save_face_model(customer_id, face_crop(await image.read()))
    return {"customer_id": customer_id, "status": "enrolled", "notice": "Consent-based demo enrollment only."}


@app.post("/recognize-face", dependencies=[Depends(require_api_key)])
async def recognize_face(image: UploadFile = File(...)) -> dict:
    if not FACE_MODEL.exists():
        raise HTTPException(status_code=409, detail="Enroll at least one consenting demo customer first.")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(FACE_MODEL))
    numeric_id, distance = recognizer.predict(face_crop(await image.read()))
    labels = json.loads(FACE_LABELS.read_text())
    recognised = distance < 70
    customer_id = labels.get(str(numeric_id)) if recognised else None
    with connection() as db:
        db.execute("INSERT INTO visits(customer_id, recognised, created_at) VALUES (?, ?, ?)",
                   (customer_id, int(recognised), now()))
    return {"customer_id": customer_id, "status": "returning_customer" if recognised else "unknown_customer",
            "distance": round(float(distance), 2)}


@app.post("/classify-product", dependencies=[Depends(require_api_key)])
async def classify_product(image: UploadFile = File(...)) -> dict:
    model_path = MODEL_DIR / "fashion_mnist.keras"
    if not model_path.exists():
        raise HTTPException(status_code=503, detail="Run: python train_product_model.py")
    from tensorflow import keras
    gray = Image.open(io.BytesIO(await image.read())).convert("L").resize((28, 28))
    pixels = np.array(gray, dtype="float32").reshape(1, 28, 28, 1) / 255.0
    model = keras.models.load_model(model_path)
    probabilities = model.predict(pixels, verbose=0)[0]
    labels = ["t-shirt/top", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot"]
    index = int(np.argmax(probabilities))
    return {"category": labels[index], "confidence": round(float(probabilities[index]), 3)}


@app.get("/dashboard/stats", dependencies=[Depends(require_api_key)])
def dashboard_stats() -> dict:
    with connection() as db:
        visits = db.execute("SELECT COUNT(*) AS total, SUM(recognised) AS returning FROM visits").fetchone()
        sentiments = db.execute("SELECT sentiment, COUNT(*) AS count FROM feedback GROUP BY sentiment").fetchall()
        chats = db.execute("SELECT COUNT(*) AS count FROM chat_logs").fetchone()["count"]
    return {"total_visits": visits["total"], "returning_visits": visits["returning"] or 0,
            "sentiment_distribution": {row["sentiment"]: row["count"] for row in sentiments}, "chat_messages": chats}
