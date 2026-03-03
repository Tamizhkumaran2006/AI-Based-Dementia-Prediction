import os
import sys
import torch
import torchvision.transforms as transforms
from PIL import Image

# -------------------------------------------------
# FIX PYTHON PATH FOR STREAMLIT
# -------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.cnn_model import create_model

# -------------------------------------------------
# CONSTANTS
# -------------------------------------------------
CLASS_NAMES = [
    "Mild Demented",
    "Moderate Demented",
    "Non Demented",
    "Very Mild Demented"
]

CONFIDENCE_THRESHOLD = 0.65  # 🔑 key control

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------
model = create_model(num_classes=4)
model_path = os.path.join(PROJECT_ROOT, "model", "dementia_model.pth")

model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# -------------------------------------------------
# IMAGE PREPROCESSING
# -------------------------------------------------
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# -------------------------------------------------
# PREDICTION WITH CONFIDENCE GATING
# -------------------------------------------------
def predict(image: Image.Image):
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)

    confidence = confidence.item()

    # 🚫 Reject low-confidence predictions
    if confidence < CONFIDENCE_THRESHOLD:
        return None, confidence

    return CLASS_NAMES[predicted.item()], confidence