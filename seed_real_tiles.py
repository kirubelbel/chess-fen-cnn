import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from model import ChessSquareCNN
import predict as p

FILES = "abcdefgh"
VALID_CLASSES = [
    "bB", "bK", "bN", "bP", "bQ", "bR",
    "empty",
    "wB", "wK", "wN", "wP", "wQ", "wR",
]


def slice_board_tiles(image_path: Path) -> list[tuple[str, Image.Image]]:
    rgb_img = Image.open(image_path).convert("RGB")
    board_img = p.extract_board_square(rgb_img).resize((512, 512), Image.Resampling.BILINEAR)
    board_arr = np.array(board_img)

    tiles: list[tuple[str, Image.Image]] = []
    for row in range(8):
        for col in range(8):
            sq_name = f"{FILES[col]}{8 - row}"
            y0, y1 = row * 64, (row + 1) * 64
            x0, x1 = col * 64, (col + 1) * 64
            tile = Image.fromarray(board_arr[y0:y1, x0:x1]).resize((64, 64), Image.Resampling.BILINEAR)
            tiles.append((sq_name, tile))
    return tiles


def inspect_and_seed(
    image_path: Path,
    weights_path: Path = Path("chess_cnn.pt"),
    dataset_dir: Path = Path("dataset/train"),
    overrides: dict[str, str] | None = None,
    seed_occupied: bool = False,
) -> None:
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

    sliced = slice_board_tiles(image_path)
    batch = torch.stack([tf(tile) for _, tile in sliced], dim=0)

    with torch.no_grad():
        probs = torch.softmax(model(batch), dim=1)

    overrides = {k.lower(): v for k, v in (overrides or {}).items()}
    saved_count = 0

    print(f"=== {image_path.name} ===")
    for idx, (sq_name, tile) in enumerate(sliced):
        top2_vals, top2_idx = torch.topk(probs[idx], k=2)
        p1, p2 = top2_vals[0].item(), top2_vals[1].item()
        c1, c2 = idx_to_class[top2_idx[0].item()], idx_to_class[top2_idx[1].item()]

        if c1 != "empty" or sq_name in overrides:
            print(f"  {sq_name}: pred={c1} ({p1:.3f}) | runner-up={c2} ({p2:.3f})")

        target_label = overrides.get(sq_name)
        if target_label is None and seed_occupied and c1 != "empty" and p1 >= 0.45 and (p1 - p2) >= 0.20:
            target_label = c1

        if target_label is not None:
            if target_label not in VALID_CLASSES:
                raise ValueError(f"Invalid label '{target_label}' for {sq_name}. Choose from {VALID_CLASSES}")
            out_dir = dataset_dir / target_label
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"real_{image_path.stem}_{sq_name}_{saved_count}.png"
            tile.save(out_file)
            saved_count += 1
            print(f"    -> Saved {sq_name} as '{target_label}' to {out_file}")

    print(f"Saved {saved_count} real tile(s) from {image_path.name}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect board predictions and seed verified real tiles.")
    parser.add_argument("image", type=Path, help="Path to board screenshot")
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="SQ=LABEL",
        help="Verified square labels, e.g. e2=wK f6=bK",
    )
    parser.add_argument(
        "--seed-confident-occupied",
        action="store_true",
        help="Also save non-empty squares with p1 >= 0.45 and margin >= 0.20",
    )
    args = parser.parse_args()

    parsed_overrides: dict[str, str] = {}
    for item in args.set:
        if "=" not in item:
            raise ValueError(f"Expected SQ=LABEL format, got '{item}'")
        sq, lbl = item.split("=", 1)
        parsed_overrides[sq.strip().lower()] = lbl.strip()

    inspect_and_seed(
        image_path=args.image,
        overrides=parsed_overrides,
        seed_occupied=args.seed_confident_occupied,
    )
