from __future__ import annotations
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from src.model.network import DualBranchWasherNet
from train.dataset import WasherDataset


# ── Loss ─────────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: float = 0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.ce = nn.CrossEntropyLoss(reduction="none")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = self.ce(logits, targets)
        pt = torch.exp(-ce)
        return (self.alpha * (1 - pt) ** self.gamma * ce).mean()


class MultiTaskLoss(nn.Module):
    def __init__(self, alpha: float = 0.7):
        super().__init__()
        self.alpha = alpha          # weight for classification loss
        self.cls_loss = FocalLoss()
        self.reg_loss = nn.MSELoss()

    def forward(
        self,
        cls_logits: torch.Tensor,
        torque_pct: torch.Tensor,
        cls_targets: torch.Tensor,
        reg_targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        l_cls = self.cls_loss(cls_logits, cls_targets)
        l_reg = self.reg_loss(torque_pct, reg_targets)
        total = self.alpha * l_cls + (1 - self.alpha) * l_reg
        return total, l_cls, l_reg


# ── Training loop ─────────────────────────────────────────────────────────────

def train(args: argparse.Namespace) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    dataset = WasherDataset(args.data_dir, augment=True)
    val_size = max(1, int(len(dataset) * 0.2))
    train_ds, val_ds = random_split(dataset, [len(dataset) - val_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=4)

    model = DualBranchWasherNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = MultiTaskLoss()

    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for m, r, cls_t, reg_t in train_loader:
            m, r = m.to(device), r.to(device)
            cls_t, reg_t = cls_t.to(device), reg_t.to(device)

            optimizer.zero_grad()
            cls_out, reg_out = model(m, r)
            loss, _, _ = criterion(cls_out, reg_out, cls_t, reg_t)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        avg_train = running_loss / len(train_loader)

        # validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for m, r, cls_t, reg_t in val_loader:
                m, r = m.to(device), r.to(device)
                cls_t, reg_t = cls_t.to(device), reg_t.to(device)
                cls_out, reg_out = model(m, r)
                loss, _, _ = criterion(cls_out, reg_out, cls_t, reg_t)
                val_loss += loss.item()
        avg_val = val_loss / len(val_loader)

        print(f"[{epoch:03d}/{args.epochs}] train={avg_train:.4f}  val={avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), args.output)
            print(f"  → saved to {args.output}")

    print("Training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="dataset/train")
    parser.add_argument("--output", default="weights/washer_model.pth")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    train(parser.parse_args())
