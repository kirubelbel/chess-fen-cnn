from pathlib import Path
from PIL import Image, ImageDraw

grid_dir = Path("debug_crops")
for crop_path in sorted(grid_dir.glob("crop_*.png")):
    img = Image.open(crop_path).convert("RGB").resize((512, 512))
    draw = ImageDraw.Draw(img)
    for i in range(9):
        pos = i * 64
        draw.line([(pos, 0), (pos, 511)], fill=(0, 255, 0), width=1)
        draw.line([(0, pos), (511, pos)], fill=(0, 255, 0), width=1)
    out = grid_dir / f"grid_{crop_path.name}"
    img.save(out)
    print(f"Saved {out}")
