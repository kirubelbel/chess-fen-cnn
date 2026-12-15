import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from PIL import Image
import torch
from torchvision import transforms

from board_splits import collect_real_samples
from fen_tools import fen_to_labels, fix_kings, labels_to_fen, slice_board_tiles
from model import ChessSquareCNN
from train_fold import CLASSES_13, load_resized_rgb


def main() -> None:
    ckpt_path = Path("chess_fold0_cnn.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    idx_to_class = ckpt.get("idx_to_class", CLASSES_13)
    tile_size = ckpt.get("tile_size", 64)
    val_boards = ckpt.get("val_boards", [])

    model = ChessSquareCNN(num_classes=len(idx_to_class))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    class_to_idx = {c: i for i, c in enumerate(idx_to_class)}
    samples = collect_real_samples(Path("real_tiles"), val_boards, class_to_idx, oversample=1)

    per_board_total = Counter()
    per_board_err = Counter()
    pair_errors = Counter()

    for path, true_idx in samples:
        stem = path.parent.parent.name
        per_board_total[stem] += 1
        img = load_resized_rgb(path, tile_size)
        x = tf(img).unsqueeze(0)
        with torch.no_grad():
            pred_idx = model(x).argmax(dim=1).item()
        if pred_idx != true_idx:
            per_board_err[stem] += 1
            pair_errors[(idx_to_class[true_idx], idx_to_class[pred_idx])] += 1

    print("Per-board held-out accuracy (Fold 0):")
    for b in val_boards:
        tot = per_board_total[b]
        err = per_board_err[b]
        acc = 100.0 * (tot - err) / max(1, tot)
        print(f"  {b:10s}: {tot - err:2d}/{tot:2d} ({acc:6.2f}%) | errors={err}")

    print("\nTop (true -> pred) confusions:")
    for (t_lbl, p_lbl), cnt in pair_errors.most_common(12):
        print(f"  {t_lbl:6s} -> {p_lbl:6s} : {cnt}")

    verified = json.loads(Path("verified_fens.json").read_text(encoding="utf-8-sig"))
    board_dir = Path("board image")
    exts = [".png", ".jpg", ".jpeg", ".webp"]
    print("\nWhole-board FEN check (with fix_kings):")
    for b in val_boards:
        img_path = next((board_dir / f"{b}{e}" for e in exts if (board_dir / f"{b}{e}").exists()), None)
        if img_path is None:
            continue
        raw_tiles = slice_board_tiles(img_path, tile_size=tile_size)
        batch = torch.stack([tf(Image.fromarray(cv2.cvtColor(t, cv2.COLOR_BGR2RGB))) for t in raw_tiles], dim=0)
        with torch.no_grad():
            probs = torch.softmax(model(batch), dim=1)
        pred_idx, notes = fix_kings(probs, idx_to_class, board_label=b)
        pred_fen = labels_to_fen([idx_to_class[i] for i in pred_idx]).split()[0]
        gt_fen = verified.get(b, "").split()[0]
        exact = (pred_fen == gt_fen) if gt_fen else False
        print(f"  {b:10s} | exact_fen={str(exact):5s} | pred={pred_fen}")
        if gt_fen and not exact:
            print(f"             | gt  ={gt_fen}")


if __name__ == "__main__":
    main()
