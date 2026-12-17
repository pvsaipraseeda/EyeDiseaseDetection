
import json
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

BASE_DIR = Path(__file__).parent
WEIGHTS_PATH = BASE_DIR / "model_weights.pth"
CLASSES_PATH = BASE_DIR / "class_names.json"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Net(nn.Module):
    """Same layers and names as the model trained in the notebook."""

    def __init__(self, num_classes=4):
        super().__init__()
        self.base = models.resnet18(weights=None)
        self.base.fc = nn.Identity()
        self.block = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.block(self.base(x))


def load_class_names():
    """Reads the id2label mapping exported from the training notebook."""
    mapping = json.loads(CLASSES_PATH.read_text())
    return [mapping[str(i)] for i in range(len(mapping))]


@st.cache_resource(show_spinner="Loading model...")
def load_model(num_classes):
    """Runs once; Streamlit reuses the result for later predictions."""
    state = torch.load(WEIGHTS_PATH, map_location=device, weights_only=True)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    model = Net(num_classes)
    model.load_state_dict(state)  # strict: fails loudly on any layer mismatch
    return model.to(device).eval()


def preprocess(image):
    """Same steps and order as training, without the random flips (augmentation only)."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224), antialias=True),
    ])
    return transform(image.convert("RGB")).unsqueeze(0)


def predict(image, model):
    with torch.no_grad():
        logits = model(preprocess(image).to(device))
    return torch.softmax(logits, dim=1)[0].cpu()


def main():
    st.set_page_config(page_title="Eye Disease Classifier")
    st.title("Eye Disease Classifier")
    

    missing = [p.name for p in (WEIGHTS_PATH, CLASSES_PATH) if not p.exists()]
    if missing:
        st.error(f"Put these files next to app.py: {', '.join(missing)}")
        st.stop()

    class_names = load_class_names()
    model = load_model(len(class_names))

    uploaded = st.file_uploader("Upload an eye image", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        return

    try:
        image = Image.open(uploaded).convert("RGB")
    except OSError:
        st.error("That file could not be read as an image.")
        return

    st.image(image, caption="Uploaded image", width=350)
    probs = predict(image, model)
    best = int(probs.argmax())

    st.subheader(f"Prediction: {class_names[best]}")
    st.metric("Confidence", f"{probs[best].item():.2%}")
    for name, p in zip(class_names, probs.tolist()):
        st.progress(p, text=f"{name}: {p:.2%}")


if __name__ == "__main__":
    main()
