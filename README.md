# Emotion Recognition using CNN

## Project Overview

This project is a deep learning-based facial emotion recognition system built using PyTorch and CNN architectures.

The model is trained on multiple emotion datasets such as:

* RAF-DB
* FERPlus
* AffectNet

The system can classify facial expressions into emotions like:

* Happy
* Sad
* Angry
* Neutral
* Fear
* Surprise
* Disgust

---

## Features

* CNN-based emotion classification
* Multi-dataset training pipeline
* Validation accuracy tracking
* Early stopping support
* Best model checkpoint saving
* Modular training structure
* PyTorch implementation

---

## Tech Stack

* Python
* PyTorch
* OpenCV
* NumPy
* Pandas
* Matplotlib

---

## Project Structure

```text
emotion-recognition-project/
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── schemas.py
│   │   ├── tracker.py
│   │   ├── inference.py
│   │   └── utils.py
│   ├── weights/
│   │   └── emotion_net_best.pt
│   ├── export_onnx.py
│   ├── requirements.txt
├── training/
│   ├── configs/
│   │   └── train.yaml
│   ├── datasets/
│   │   ├── prepare_metadata.py
│   │   └── emotion_dataset.py
│   ├── models/
│   │   ├── emotion_net.py
│   │   └── losses.py
│   ├── train.py
│   └── utils.py
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── EmotionCanvas.jsx
│   │   ├── api.js
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
└── README.md

```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/emotion-recognition-cnn.git
```

Move into project folder:

```bash
cd emotion-recognition-cnn
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Training

Run:

```bash
python train.py
```

---

## Run the Application

```bash
uvicorn backend.main:app --reload
```

---

## Model Training Output Example

```text
Epoch 6/25 | train_loss=1.1364 | train_acc=0.6682
val_loss=0.9548 | val_acc=0.7511
Saved Best Model -> checkpoints/emotion_net_best.pt
```

---

## Future Improvements

* Real-time webcam emotion detection
* Deploy using FastAPI
* Add transformer-based models
* Improve accuracy with data augmentation
* Mobile deployment

---

## Author

Abhinav Rajesh

---

## License

This project is for educational and research purposes.

---

# 6. Add Files to Git

```bash
git add .
```

---

# 7. Commit the Project

```bash
git commit -m "Initial commit"
```

---

# 8. Connect GitHub Repository

Replace YOUR_USERNAME with your GitHub username.

```bash
git remote add origin https://github.com/YOUR_USERNAME/emotion-recognition-cnn.git
```

---

# 9. Push to GitHub

```bash
git branch -M main
git push -u origin main
```

---

# 10. Done

© Abhinav Rajesh
