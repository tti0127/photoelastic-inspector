from __future__ import annotations
import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T

from src.processing.detector import WasherDetector
from src.processing.corrector import EnvironmentCorrector

# torque → class  (same thresholds as network.py)
def _torque_to_class(torque: float) -> int:
    if torque <= 3.0:
        return 2   # 위험
    if torque <= 7.0:
        return 1   # 주의
    return 0       # 정상


_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    T.RandomRotation(15),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_VAL_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class WasherDataset(Dataset):
    """
    Directory layout:
        root/
            <torque_value>/   e.g.  0/, 5/, 10/
                img001.jpg
                ...
    """

    def __init__(self, root: str, augment: bool = True):
        self.samples: list[tuple[str, float]] = []
        self.transform = _TRANSFORM if augment else _VAL_TRANSFORM
        self.detector = WasherDetector()
        self.corrector = EnvironmentCorrector()

        for folder in os.listdir(root):
            try:
                torque = float(folder)
            except ValueError:
                continue
            folder_path = os.path.join(root, folder)
            for fname in os.listdir(folder_path):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append((os.path.join(folder_path, fname), torque))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple:
        path, torque = self.samples[idx]
        image = Image.open(path).convert("RGB")

        m_region, r_region, _ = self.detector.detect(image)

        if m_region is None:
            # fallback: use full image as M, dummy R
            m_region = image
            r_region = image

        m_corrected = self.corrector.correct(m_region, r_region)

        m_tensor = self.transform(m_corrected)
        r_tensor = self.transform(r_region.convert("RGB"))
        cls_label = torch.tensor(_torque_to_class(torque), dtype=torch.long)
        reg_label = torch.tensor([torque], dtype=torch.float32)

        return m_tensor, r_tensor, cls_label, reg_label
