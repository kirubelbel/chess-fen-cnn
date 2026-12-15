import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from board_splits import collect_real_samples
from model import ChessSquareCNN

CLASSES_13 = ["bB", "bK", "bN", "bP", "bQ", "bR", "empty", "wB", "wK", "wN", "wP", "wQ", "wR"]
EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def load_resized_rgb(path: Path, tile_size: int) -> Image.Image:
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    resized = cv2.resize(bgr, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


class TileDataset(Dataset):
    def __init__(self, samples: List[Tuple[Path, int]], tile_size: int, augment: bool):
        self.samples = samples
        self.tile_size = tile_size
        self.augment = augment

        aug_list = []
        if augment:
            aug_list.extend([
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10, hue=0.02),
                transforms.RandomAffine(degrees=0, translate=(0.03, 0.03), scale=(0.97, 1.03)),
            ])
        aug_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.tf = transforms.Compose(aug_list)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = load_resized_rgb(path, self.tile_size)
        return self.tf(img), label


def collect_synthetic_samples(synth_root: Path, class_to_idx: Dict[str, int]) -> List[Tuple[Path, int]]:
    samples: List[Tuple[Path, int]] = []
    if not synth_root.exists():
        return samples
    for cls_dir in synth_root.iterdir():
        if not cls_dir.is_dir() or cls_dir.name not in class_to_idx:
            continue
        cls_idx = class_to_idx[cls_dir.name]
        for f in cls_dir.iterdir():
            if f.is_file() and f.suffix.lower() in EXTS and not f.name.startswith("real_"):
                samples.append((f, cls_idx))
    return samples


def build_model(arch: str, num_classes: int) -> nn.Module:
    if arch == "cnn":
        return ChessSquareCNN(num_classes=num_classes)
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    raise ValueError(f"Unsupported architecture: {arch}")


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.numel()
    return (100.0 * correct / total) if total > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--folds-json", type=Path, default=Path("board_folds.json"))
    parser.add_argument("--real-root", type=Path, default=Path("real_tiles"))
    parser.add_argument("--synth-dir", type=Path, default=Path("dataset/train"))
    parser.add_argument("--oversample", type=int, default=6)
    parser.add_argument("--tile-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--arch", choices=["cnn", "resnet18"], default="cnn")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed + args.fold)
    random.seed(args.seed + args.fold)
    np.random.seed(args.seed + args.fold)

    folds = json.loads(args.folds_json.read_text(encoding="utf-8-sig"))
    fold_spec = folds[args.fold]
    train_boards = fold_spec["train"]
    val_boards = fold_spec["val"]

    class_to_idx = {c: i for i, c in enumerate(CLASSES_13)}

    real_train = collect_real_samples(args.real_root, train_boards, class_to_idx, oversample=args.oversample)
    synth_train = collect_synthetic_samples(args.synth_dir, class_to_idx)
    train_samples = real_train + synth_train

    val_samples = collect_real_samples(args.real_root, val_boards, class_to_idx, oversample=1)

    print(f"Fold {args.fold} | arch={args.arch} | tile={args.tile_size}px | oversample={args.oversample}x")
    print(f"  Train tiles: {len(train_samples)} (real={len(real_train)}, synth={len(synth_train)})")
    print(f"  Val tiles (held-out {len(val_boards)} boards): {len(val_samples)}")

    train_loader = DataLoader(TileDataset(train_samples, args.tile_size, augment=True), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TileDataset(val_samples, args.tile_size, augment=False), batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.arch, len(CLASSES_13)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val = 0.0
    out_ckpt = Path(f"chess_fold{args.fold}_{args.arch}.pt")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * y.size(0)

        train_loss = running_loss / max(1, len(train_samples))
        val_acc = evaluate(model, val_loader, device)
        if val_acc >= best_val:
            best_val = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "idx_to_class": CLASSES_13,
                "arch": args.arch,
                "tile_size": args.tile_size,
                "fold": args.fold,
                "val_boards": val_boards,
                "best_val_acc": best_val,
            }, out_ckpt)
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | Loss: {train_loss:.4f} | Val Acc: {val_acc:.2f}% (Best: {best_val:.2f}%)")

    print(f"Saved best Fold {args.fold} checkpoint to {out_ckpt} (Best Held-Out Val Acc: {best_val:.2f}%)")


if __name__ == "__main__":
    main()
