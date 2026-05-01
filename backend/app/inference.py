import base64
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from io import BytesIO

from insightface.app import FaceAnalysis
from training.models.emotion_net import ScratchEmotionNet

IDX2LABEL = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "sad",
    5: "surprise",
    6: "neutral"
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class EmotionEngine:
    def __init__(self, weight_path="backend/weights/emotion_net_best.pt"):
        self.model = ScratchEmotionNet(num_classes=7).to(DEVICE)
        ckpt = torch.load(weight_path, map_location=DEVICE)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.detector = FaceAnalysis(
            allowed_modules=['detection'],
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        self.detector.prepare(ctx_id=0 if DEVICE == "cuda" else -1, det_size=(640, 640))

    def preprocess_face(self, face_img):
        face_img = cv2.resize(face_img, (112, 112))
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        face_img = (face_img - mean) / std
        face_img = np.transpose(face_img, (2, 0, 1))
        return torch.tensor(face_img, dtype=torch.float32).unsqueeze(0)

    def decode_base64_image(self, b64str):
        data = base64.b64decode(b64str.split(",")[-1])
        img = Image.open(BytesIO(data)).convert("RGB")
        img = np.array(img)[:, :, ::-1].copy()
        return img

    @torch.no_grad()
    def predict_frame(self, frame_bgr):
        faces = self.detector.get(frame_bgr)
        detections = []

        for face in faces:
            x1, y1, x2, y2 = map(int, face.bbox)
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame_bgr.shape[1] - 1, x2)
            y2 = min(frame_bgr.shape[0] - 1, y2)

            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            inp = self.preprocess_face(crop).to(DEVICE)
            logits = self.model(inp, None)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]

            detections.append(((x1, y1, x2, y2), probs))

        return detections
