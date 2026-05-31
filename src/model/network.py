import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from .cbam import CBAM

CLASS_LABELS = ["정상 (Safe)", "주의 (Warning)", "위험 (Danger)"]

# torque thresholds (Nm): ≤3 → Danger, 3~7 → Warning, >7 → Safe
TORQUE_THRESHOLDS = (3.0, 7.0)


class DualBranchWasherNet(nn.Module):
    """
    Dual-Branch ResNet-50 + CBAM for photoelastic washer inspection.

    Inputs:
        m_img: measurement region (stress-sensitive area)
        r_img: reference region  (near-zero stress, used for env correction)
    Outputs:
        cls_logits : (B, 3)  — Safe / Warning / Danger
        torque_pct : (B, 1)  — predicted torque 0~100 %
    """

    FEAT_DIM = 2048

    def __init__(self, num_classes: int = 3):
        super().__init__()

        def _backbone():
            net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            # drop avgpool and fc → outputs [B, 2048, H, W]
            return nn.Sequential(*list(net.children())[:-2])

        self.m_branch = _backbone()
        self.r_branch = _backbone()

        combined = self.FEAT_DIM * 2          # 4096 after concat
        self.cbam = CBAM(combined)
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Linear(combined, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )
        self.regressor = nn.Sequential(
            nn.Linear(combined, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1),
            nn.Sigmoid(),
        )

    def forward(
        self, m_img: torch.Tensor, r_img: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m_feat = self.m_branch(m_img)   # [B, 2048, H, W]
        r_feat = self.r_branch(r_img)

        if m_feat.shape[2:] != r_feat.shape[2:]:
            r_feat = F.interpolate(r_feat, size=m_feat.shape[2:])

        feat = self.cbam(torch.cat([m_feat, r_feat], dim=1))
        feat = self.pool(feat).flatten(1)                # [B, 4096]

        cls_logits = self.classifier(feat)
        torque_pct = self.regressor(feat) * 100          # 0~100 %

        return cls_logits, torque_pct
