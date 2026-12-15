from pathlib import Path
from urllib.parse import quote
import torch
from model import ChessSquareCNN
from fen_tools import labels_to_fen, predict_board


def main(board_dir: Path = Path("board image"), weights_path: Path = Path("chess_cnn.pt")) -> None:
    ckpt = torch.load(weights_path, map_location="cpu")
    idx_to_class = ckpt["idx_to_class"]
    model = ChessSquareCNN(num_classes=len(idx_to_class))
    model.load_state_dict(ckpt["model_state_dict"])

    exts = {".png", ".jpg", ".jpeg", ".webp"}
    images = sorted([f for f in board_dir.iterdir() if f.is_file() and f.suffix.lower() in exts])

    out_lines = []
    for img_path in images:
        labels, probs, notes = predict_board(img_path, model, idx_to_class, tile_size=64)
        fen = labels_to_fen(labels)
        url = f"https://lichess.org/editor/{quote(fen, safe='/')}"
        warn_str = " | ".join(notes) if notes else "OK"
        print(f"{img_path.name:14s} -> {fen.split()[0]}  [{warn_str}]")
        out_lines.append(f"{img_path.stem}\t{fen}\t{url}\t{warn_str}")

    Path("fen_candidates.tsv").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print("\nSaved fen_candidates.tsv")


if __name__ == "__main__":
    main()
