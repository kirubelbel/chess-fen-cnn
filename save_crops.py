from pathlib import Path
from PIL import Image
import predict as p

out_dir = Path("debug_crops")
out_dir.mkdir(exist_ok=True)

for name in ["board13.png", "board18.png", "board19.png", "board20.png", "board16.png"]:
    src = Path("board image") / name
    if not src.exists():
        continue
    crop = p.extract_board_square(Image.open(src).convert("RGB")).resize((512, 512), Image.Resampling.BILINEAR)
    crop.save(out_dir / f"crop_{name}")
    print(f"Saved {out_dir / f'crop_{name}'}")
