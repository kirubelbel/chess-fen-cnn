from pathlib import Path
from urllib.parse import quote
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from model import ChessSquareCNN
from fen_tools import fix_kings, labels_to_fen
import predict as p


def main(board_dir: Path = Path("board image"), weights_path: Path = Path("chess_cnn.pt")) -> None:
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

    lines = []
    for img_path in images:
        crop = p.extract_board_square(Image.open(img_path).convert("RGB")).resize((512, 512), Image.Resampling.BILINEAR)
        arr = np.array(crop)
        tiles = [
            tf(Image.fromarray(arr[r * 64:(r + 1) * 64, c * 64:(c + 1) * 64]))
            for r in range(8) for c in range(8)
        ]
        with torch.no_grad():
            probs = torch.softmax(model(torch.stack(tiles, dim=0)), dim=1)

        pred_idx, notes = fix_kings(probs, idx_to_class, board_label=img_path.name)
        labels = [idx_to_class[i] for i in pred_idx]
        fen = labels_to_fen(labels)
        url = f"https://lichess.org/editor/{quote(fen, safe='/')}"
        lines.append(f"{img_path.name}\n  FEN: {fen}\n  URL: {url}\n  Notes: {notes if notes else 'none'}\n")

    out_path = Path("lichess_review.txt")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(images)} board entries to {out_path}")


if __name__ == "__main__":
    main()
