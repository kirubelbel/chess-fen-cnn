import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageGrab
import torch
from torchvision import transforms

from model import ChessSquareCNN

PIECE_TO_FEN = {
    "wP": "P", "wN": "N", "wB": "B", "wR": "R", "wQ": "Q", "wK": "K",
    "bP": "p", "bN": "n", "bB": "b", "bR": "r", "bQ": "q", "bK": "k",
}


def load_input_image(arg_path: str | None) -> Image.Image:
    if arg_path:
        path = Path(arg_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        return Image.open(path).convert("RGB")

    clip = ImageGrab.grabclipboard()
    if isinstance(clip, Image.Image):
        return clip.convert("RGB")
    if isinstance(clip, list) and clip:
        first_path = Path(clip[0])
        if first_path.exists():
            return Image.open(first_path).convert("RGB")

    raise RuntimeError(
        "No image found in clipboard. Take a screenshot (e.g. Win+Shift+S) "
        "or pass an image path: python predict.py board.png"
    )


def extract_board_square(rgb_img: Image.Image) -> Image.Image:
    """Keeps already-square board snips intact; otherwise finds the largest square board contour."""
    w, h = rgb_img.size
    aspect = w / float(max(1, h))
    if 0.90 <= aspect <= 1.12:
        arr = np.array(rgb_img)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        col_means = gray.mean(axis=0)
        left = 0
        while left < int(w * 0.04) and col_means[left] < 75:
            left += 1
        right = w
        while right > int(w * 0.96) and col_means[right - 1] < 75:
            right -= 1
        cropped = rgb_img.crop((left, 0, right, h)); cw, ch = cropped.size; side = min(cw, ch); ox, oy = (cw - side) // 2, (ch - side) // 2; return cropped.crop((ox, oy, ox + side, oy + side))

    arr = np.array(rgb_img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = 0.20 * (w * h)
    best_box = None
    best_area = 0.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bh == 0:
            continue
        box_aspect = bw / float(bh)
        if 0.88 <= box_aspect <= 1.15 and area > best_area:
            best_area = area
            best_box = (x, y, bw, bh)

    if best_box is not None:
        x, y, bw, bh = best_box
        return Image.fromarray(arr[y : y + bh, x : x + bw]).convert("RGB")

    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return rgb_img.crop((left, top, left + side, top + side))


def copy_to_clipboard_windows(text: str) -> bool:
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        root.clipboard_clear()
        root.clipboard_append(text)
        root.update()
        root.destroy()
        return True
    except Exception:
        return False


def predict_fen(
    weights_path: Path = Path("chess_cnn.pt"),
    image_arg: str | None = None,
) -> str:
    if not weights_path.exists():
        raise FileNotFoundError(f"Checkpoint '{weights_path}' not found. Run train.py first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(weights_path, map_location=device)
    idx_to_class = checkpoint["idx_to_class"]

    model = ChessSquareCNN(num_classes=len(idx_to_class)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    raw_img = load_input_image(image_arg)
    board_img = extract_board_square(raw_img).resize((512, 512), Image.Resampling.BILINEAR)
    board_arr = np.array(board_img)

    tile_size = 512 // 8
    tiles = []
    for row in range(8):
        for col in range(8):
            y0, y1 = row * tile_size, (row + 1) * tile_size
            x0, x1 = col * tile_size, (col + 1) * tile_size
            tile_pil = Image.fromarray(board_arr[y0:y1, x0:x1])
            tiles.append(transform(tile_pil))

    batch = torch.stack(tiles, dim=0).to(device)  # (64, 3, 64, 64)
    with torch.no_grad():
        logits = model(batch)
        probs = torch.softmax(logits, dim=1).cpu()
        pred_indices = probs.argmax(dim=1).tolist()

    pred_labels = [idx_to_class[i] for i in pred_indices]
    warnings = []
    files = "abcdefgh"

    for sq_idx in range(64):
        r, c = divmod(sq_idx, 8)
        sq_name = f"{files[c]}{8 - r}"
        top2_vals, top2_idx = torch.topk(probs[sq_idx], k=2)
        p1, p2 = top2_vals[0].item(), top2_vals[1].item()
        c1, c2 = idx_to_class[top2_idx[0].item()], idx_to_class[top2_idx[1].item()]
        if p1 < 0.65 or (p1 - p2) < 0.25:
            warnings.append(
                f"Low confidence at {sq_name}: {c1} ({p1:.3f}) vs runner-up {c2} ({p2:.3f})"
            )

    ranks = []
    raw_rows = []
    for row in range(8):
        row_labels = pred_labels[row * 8 : (row + 1) * 8]
        raw_rows.append("".join(PIECE_TO_FEN.get(lbl, "?") for lbl in row_labels))
        fen_row = ""
        empty_count = 0
        for lbl in row_labels:
            if lbl == "empty":
                empty_count += 1
            else:
                if empty_count > 0:
                    fen_row += str(empty_count)
                    empty_count = 0
                fen_row += PIECE_TO_FEN.get(lbl, "?")
        if empty_count > 0:
            fen_row += str(empty_count)
        ranks.append(fen_row)

    flat_pieces = "".join(raw_rows)
    if flat_pieces.count("K") != 1:
        warnings.append(f"Impossible white king count: {flat_pieces.count('K')} (expected 1)")
    if flat_pieces.count("k") != 1:
        warnings.append(f"Impossible black king count: {flat_pieces.count('k')} (expected 1)")
    if flat_pieces.count("P") > 8:
        warnings.append(f"Impossible white pawn count: {flat_pieces.count('P')} (max 8)")
    if flat_pieces.count("p") > 8:
        warnings.append(f"Impossible black pawn count: {flat_pieces.count('p')} (max 8)")

    edge_pawns = sum(1 for ch in (raw_rows[0] + raw_rows[7]) if ch in ("P", "p"))
    if edge_pawns > 0:
        warnings.append(f"Pawn(s) detected on top/bottom row ({edge_pawns})")

    for w in warnings:
        print("Warning:", w)

    board_fen = "/".join(ranks)
    full_fen = f"{board_fen} w KQkq - 0 1"
    return full_fen


if __name__ == "__main__":
    img_path = sys.argv[1] if len(sys.argv) > 1 else None
    fen = predict_fen(image_arg=img_path)
    copied = copy_to_clipboard_windows(fen)
    print("FEN:", fen)
    print("Copied to clipboard:", copied)
