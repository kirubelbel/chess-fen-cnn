from pathlib import Path
import cv2
import numpy as np

out_dir = Path("grid_checks")
for name in ["board13.png", "board15.png"]:
    p = out_dir / f"crop_{name}"
    if not p.exists():
        continue
    img = cv2.imread(str(p))
    h, w = img.shape[:2]
    strip_w = 80
    left = img[:, :strip_w]
    right = img[:, w - strip_w:]
    top = cv2.rotate(img[:strip_w, :], cv2.ROTATE_90_CLOCKWISE)
    bottom = cv2.rotate(img[h - strip_w:, :], cv2.ROTATE_90_CLOCKWISE)
    divider = np.full((h, 6, 3), 255, dtype=np.uint8)
    combined = np.hstack([left, divider, right, divider, top, divider, bottom])
    out_file = out_dir / f"seams_{name}"
    cv2.imwrite(str(out_file), combined)
    print(f"Saved {out_file}")
