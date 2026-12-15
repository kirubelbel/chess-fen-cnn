from pathlib import Path
import cv2
from PIL import Image
import numpy as np
import predict as p


def draw_grid(bgr_img, out_path: Path):
    vis = bgr_img.copy()
    h, w = vis.shape[:2]
    for i in range(9):
        x = int(round(i * w / 8))
        y = int(round(i * h / 8))
        cv2.line(vis, (x, 0), (x, h - 1), (0, 0, 255), 2)
        cv2.line(vis, (0, y), (w - 1, y), (0, 0, 255), 2)
    cv2.imwrite(str(out_path), vis)
    print(f"Saved {out_path} ({w}x{h})")


out_dir = Path("grid_checks")
out_dir.mkdir(exist_ok=True)

for name in ["board13.png", "board15.png"]:
    src = Path("board image") / name
    if not src.exists():
        print(f"Missing {src}")
        continue
    raw = cv2.imread(str(src))
    draw_grid(raw, out_dir / f"raw_{name}")

    crop_pil = p.extract_board_square(Image.open(src).convert("RGB"))
    crop_bgr = cv2.cvtColor(np.array(crop_pil), cv2.COLOR_RGB2BGR)
    draw_grid(crop_bgr, out_dir / f"crop_{name}")
