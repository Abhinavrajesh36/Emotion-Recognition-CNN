from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
import cv2
import numpy as np

from .inference import EmotionEngine, IDX2LABEL
from .tracker import EmotionTracker

app = FastAPI(title="Emotion Recognition API")

engine = EmotionEngine()
tracker = EmotionTracker()

class FrameRequest(BaseModel):
    image_base64: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict-frame")
def predict_frame(req: FrameRequest):
    frame = engine.decode_base64_image(req.image_base64)
    raw = engine.predict_frame(frame)
    tracked = tracker.update(raw)

    out = []
    for item in tracked:
        probs = np.array(item["probs"])
        label_idx = int(probs.argmax())
        out.append({
            "id": item["id"],
            "box": item["box"],
            "emotion": IDX2LABEL[label_idx],
            "confidence": float(probs[label_idx]),
            "probs": item["probs"]
        })
    return {"results": out}

@app.websocket("/ws/emotion")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_json()
            frame = engine.decode_base64_image(data["image_base64"])
            raw = engine.predict_frame(frame)
            tracked = tracker.update(raw)

            out = []
            for item in tracked:
                probs = np.array(item["probs"])
                label_idx = int(probs.argmax())
                out.append({
                    "id": item["id"],
                    "box": item["box"],
                    "emotion": IDX2LABEL[label_idx],
                    "confidence": float(probs[label_idx]),
                    "probs": item["probs"]
                })

            await websocket.send_json({"results": out})
    except WebSocketDisconnect:
        print("Client disconnected")
