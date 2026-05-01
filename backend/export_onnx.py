import torch
from training.models.emotion_net import ScratchEmotionNet

ckpt = torch.load("backend/weights/emotion_net_best.pt", map_location="cpu")
model = ScratchEmotionNet(num_classes=7)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

dummy = torch.randn(1, 3, 112, 112)
torch.onnx.export(
    model,
    (dummy, None),
    "backend/weights/emotion_net.onnx",
    input_names=["images", "labels"],
    output_names=["logits"],
    opset_version=17,
    dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}}
)

print("Exported ONNX model.")
