from __future__ import annotations
import torch
import torchvision.transforms as T
from PIL import Image
from .network import DualBranchWasherNet, CLASS_LABELS

_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class Inspector:
    def __init__(self, weights_path: str, device: str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model = DualBranchWasherNet().to(device)
        self.model.load_state_dict(torch.load(weights_path, map_location=device))
        self.model.eval()

    def predict(self, m_region: Image.Image, r_region: Image.Image) -> dict:
        m = _TRANSFORM(m_region.convert("RGB")).unsqueeze(0).to(self.device)
        r = _TRANSFORM(r_region.convert("RGB")).unsqueeze(0).to(self.device)

        with torch.no_grad():
            cls_logits, torque_pct = self.model(m, r)
            probs = torch.softmax(cls_logits, dim=1)[0]
            pred = probs.argmax().item()

        return {
            "class": pred,
            "label": CLASS_LABELS[pred],
            "confidence": probs[pred].item() * 100,
            "torque_pct": torque_pct[0, 0].item(),
        }
