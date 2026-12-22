"""Export the trained PyTorch weights to ONNX and copy the upload page, ready for `vercel deploy`."""
import shutil
from pathlib import Path

import torch
from torchvision import models

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

model = models.resnet18(weights=None)
model.fc = torch.nn.Sequential(
    torch.nn.Linear(model.fc.in_features, 256),
    torch.nn.ReLU(),
    torch.nn.Dropout(0.3),
    torch.nn.Linear(256, 20),
)
state = torch.load(ROOT / "indian_food_classifier.pth", map_location="cpu", weights_only=True)
model.load_state_dict(state)
model.eval()

torch.onnx.export(
    model,
    torch.zeros(1, 3, 224, 224),
    str(HERE / "model.onnx"),
    input_names=["image"],
    output_names=["logits"],
    opset_version=17,
    dynamo=False,
)
shutil.copytree(ROOT / "static", HERE / "static", dirs_exist_ok=True)
print("Ready: run `vercel deploy --prod` in", HERE)
