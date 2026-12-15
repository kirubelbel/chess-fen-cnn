from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
import predict as p

FILES = "abcdefgh"
CLASSES_13 = ["bB", "bK", "bN", "bP", "bQ", "bR", "empty", "wB", "wK", "wN", "wP", "wQ", "wR"]
LABEL_TO_FEN = {
    "wK": "K", "wQ": "Q", "wR": "R", "wB": "B", "wN": "N", "wP": "P",
    "bK": "k", "bQ": "q", "bR": "r", "bB": "b", "bN": "n", "bP": "p",
    "empty": None,
}
FEN_TO_LABEL = {v: k for k, v in LABEL_TO_FEN.items() if v is not None}


def fix_kings(probs: torch.Tensor, idx_to_class: list[str], board_label: str = "") -> tuple[list[int], list[str]]:
    """
    probs: (64, C) tensor of probabilities.
    Enforces at most one wK and one bK, logging warnings when deduplicating or missing.
    """
    pred = probs.argmax(dim=1).tolist()
    notes: list[str] = []
    prefix = f"[{board_label}] " if board_label else ""

    for color in ("w", "b"):
        k_name = f"{color}K"
        if k_name not in idx_to_class:
            continue
        k_idx = idx_to_class.index(k_name)
        ks = [sq for sq, cls_idx in enumerate(pred) if cls_idx == k_idx]

        if len(ks) > 1:
            keep = max(ks, key=lambda sq: probs[sq, k_idx].item())
            dropped = []
            for sq in ks:
                if sq != keep:
                    p_vec = probs[sq].clone()
                    p_vec[k_idx] = 0.0
                    new_idx = p_vec.argmax().item()
                    pred[sq] = new_idx
                    dropped.append(f"{sq_name(sq)}->{idx_to_class[new_idx]}")
            msg = f"{prefix}WARNING: multiple {k_name} at {[sq_name(s) for s in ks]}; kept {sq_name(keep)} ({probs[keep, k_idx]:.2f}), reassigned {', '.join(dropped)}"
            print(msg)
            notes.append(msg)
        elif len(ks) == 0:
            msg = f"{prefix}WARNING: no {k_name} found"
            print(msg)
            notes.append(msg)

    return pred, notes


def sq_name(sq: int) -> str:
    row, col = divmod(sq, 8)
    return f"{FILES[col]}{8 - row}"


def labels_to_fen(labels: list[str], turn: str = "w") -> str:
    rows = []
    for r in range(8):
        empty_run = 0
        parts = []
        for c in range(8):
            ch = LABEL_TO_FEN.get(labels[r * 8 + c])
            if ch is None:
                empty_run += 1
            else:
                if empty_run > 0:
                    parts.append(str(empty_run))
                    empty_run = 0
                parts.append(ch)
        if empty_run > 0:
            parts.append(str(empty_run))
        rows.append("".join(parts))
    return f"{'/'.join(rows)} {turn} - - 0 1"


def fen_to_labels(fen: str) -> list[str]:
    board_part = fen.strip().split()[0]
    ranks = board_part.split("/")
    if len(ranks) != 8:
        raise ValueError(f"Expected 8 ranks in FEN, got {len(ranks)}: {fen}")
    labels: list[str] = []
    for rank in ranks:
        for ch in rank:
            if ch.isdigit():
                labels.extend(["empty"] * int(ch))
            elif ch in FEN_TO_LABEL:
                labels.append(FEN_TO_LABEL[ch])
            else:
                raise ValueError(f"Unexpected FEN character '{ch}' in {fen}")
        if len(labels) % 8 != 0:
            raise ValueError(f"Rank '{rank}' does not sum to 8 squares in FEN: {fen}")
    if len(labels) != 64:
        raise ValueError(f"Expected 64 squares, got {len(labels)}")
    return labels


def slice_board_tiles(img_path: Path, tile_size: int = 64) -> list[np.ndarray]:
    """Extracts 64 BGR tiles of size (tile_size, tile_size) using cv2.INTER_AREA."""
    crop_pil = p.extract_board_square(Image.open(img_path).convert("RGB"))
    crop_bgr = cv2.cvtColor(np.array(crop_pil), cv2.COLOR_RGB2BGR)
    board_px = tile_size * 8
    resized = cv2.resize(crop_bgr, (board_px, board_px), interpolation=cv2.INTER_AREA)

    tiles: list[np.ndarray] = []
    for r in range(8):
        for c in range(8):
            tile = resized[r * tile_size:(r + 1) * tile_size, c * tile_size:(c + 1) * tile_size]
            tiles.append(tile)
    return tiles


def save_verified_board_tiles(img_path: Path, verified_fen: str, out_root: Path = Path("real_tiles"), tile_size: int = 64) -> int:
    labels = fen_to_labels(verified_fen)
    tiles = slice_board_tiles(img_path, tile_size=tile_size)
    board_stem = img_path.stem
    saved = 0
    for sq, (tile, lbl) in enumerate(zip(tiles, labels)):
        target_dir = out_root / board_stem / lbl
        target_dir.mkdir(parents=True, exist_ok=True)
        out_file = target_dir / f"{board_stem}_{sq:02d}_{sq_name(sq)}.png"
        cv2.imwrite(str(out_file), tile)
        saved += 1
    return saved

def predict_board(img_path: Path, model, idx_to_class: list[str], tile_size: int = 64):
    """Runs inference on all 64 tiles using cv2.INTER_AREA and applies fix_kings."""
    from torchvision import transforms

    tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    raw_tiles = slice_board_tiles(img_path, tile_size=tile_size)
    # slice_board_tiles returns BGR numpy arrays; convert to RGB tensors
    batch = torch.stack([tf(cv2.cvtColor(t, cv2.COLOR_BGR2RGB)) for t in raw_tiles], dim=0)

    model.eval()
    with torch.no_grad():
        logits = model(batch)
        probs = torch.softmax(logits, dim=1)

    pred_idx, king_notes = fix_kings(probs, idx_to_class, board_label=img_path.name)
    labels = [idx_to_class[i] for i in pred_idx]
    return labels, probs, king_notes
