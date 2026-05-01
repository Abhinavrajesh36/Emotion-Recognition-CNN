from collections import deque
import numpy as np

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = max(1, (boxA[2] - boxA[0])) * max(1, (boxA[3] - boxA[1]))
    areaB = max(1, (boxB[2] - boxB[0])) * max(1, (boxB[3] - boxB[1]))
    return inter / float(areaA + areaB - inter + 1e-6)

class Track:
    def __init__(self, track_id, box, probs, max_hist=8):
        self.track_id = track_id
        self.box = box
        self.history = deque(maxlen=max_hist)
        self.history.append(probs)
        self.missed = 0

    def update(self, box, probs):
        self.box = box
        self.history.append(probs)
        self.missed = 0

    def smooth_probs(self):
        return np.mean(np.stack(list(self.history), axis=0), axis=0)

class EmotionTracker:
    def __init__(self, iou_thresh=0.3, max_missed=10):
        self.tracks = []
        self.next_id = 1
        self.iou_thresh = iou_thresh
        self.max_missed = max_missed

    def update(self, detections):
        # detections: list of (box, probs)
        matched = set()
        for track in self.tracks:
            best_iou = 0
            best_j = -1
            for j, (box, probs) in enumerate(detections):
                if j in matched:
                    continue
                score = iou(track.box, box)
                if score > best_iou:
                    best_iou = score
                    best_j = j
            if best_iou > self.iou_thresh and best_j >= 0:
                box, probs = detections[best_j]
                track.update(box, probs)
                matched.add(best_j)
            else:
                track.missed += 1

        for j, (box, probs) in enumerate(detections):
            if j not in matched:
                self.tracks.append(Track(self.next_id, box, probs))
                self.next_id += 1

        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]

        results = []
        for t in self.tracks:
            results.append({
                "id": t.track_id,
                "box": list(map(int, t.box)),
                "probs": t.smooth_probs().tolist()
            })
        return results
