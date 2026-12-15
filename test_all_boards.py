from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from model import ChessSquareCNN
import predict as p

FILES = "abcdefgh"


def run_all(board_dir: Path = Path("board image"), weights_path: Path = Path("chess_cnn.pt")) -> None:
    if not board_dir.exists():
        print(f"Directory '{board_dir}' not found.")
        return

    ckpt = torch.load(weights_path, map_location="cpu")
    idx_to_class = ckpt["idx_to_class"]

    model = ChessSquareCNN(num_classes=len(idx_to_class))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tf = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    exts = {".png", ".jpg", ".jpeg", ".webp"}
    images = sorted([f for f in board_dir.iterdir() if f.is_file() and f.suffix.lower() in exts])

    if not images:
        print(f"No image files found in '{board_dir}'.")
        return

    print(f"Found {len(images)} image(s) in '{board_dir}'.\n")

    for img_path in images:
        rgb_img = Image.open(img_path).convert("RGB")
        board_img = p.extract_board_square(rgb_img).resize((512, 512), Image.Resampling.BILINEAR)
        board_arr = np.array(board_img)

        tiles = []
        sq_names = []
        for row in range(8):
            for col in range(8):
                sq_names.append(f"{FILES[col]}{8 - row}")
                tile = Image.fromarray(board_arr[row * 64:(row + 1) * 64, col * 64:(col + 1) * 64])
                tiles.append(tf(tile))

        with torch.no_grad():
            probs = torch.softmax(model(torch.stack(tiles, dim=0)), dim=1)

        warnings = []
        occupied = []
        for i, sq in enumerate(sq_names):
            top2_vals, top2_idx = torch.topk(probs[i], k=2)
            p1, p2 = top2_vals[0].item(), top2_vals[1].item()
            c1, c2 = idx_to_class[top2_idx[0].item()], idx_to_class[top2_idx[1].item()]

            if c1 != "empty":
                occupied.append(f"{sq}:{c1}({p1:.2f})")

            if p1 < 0.65 or (p1 - p2) < 0.25:
                warnings.append(f"{sq}={c1}({p1:.2f}) vs {c2}({p2:.2f})")

        status = "CLEAN" if not warnings else f"{len(warnings)} WARN"
        print(f"[{status}] {img_path.name} ({rgb_img.size[0]}x{rgb_img.size[1]})")
        print(f"  Occupied: {', '.join(occupied) if occupied else 'none'}")
        if warnings:
            print(f"  Low-conf: {', '.join(warnings)}")
        print()


if __name__ == "__main__":
    run_all()
