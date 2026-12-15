import hashlib
import random
import urllib.request
from pathlib import Path
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

CLASSES = ["bB", "bK", "bN", "bP", "bQ", "bR", "empty", "wB", "wK", "wN", "wP", "wQ", "wR"]
PIECES = [c for c in CLASSES if c != "empty"]

NEO_BASE = "https://images.chesscomfiles.com/chess-themes/pieces/neo/150"
CLASSIC_BASE = "https://images.chesscomfiles.com/chess-themes/pieces/classic/150"
BASES_BASE = "https://images.chesscomfiles.com/chess-themes/pieces/bases/150"
ICY_SEA_BASE = "https://images.chesscomfiles.com/chess-themes/pieces/icy_sea/150"

BOARD_THEMES = [
    ((240, 217, 181), (181, 83, 68)),    # Chess.com Brown / Coral-Red
    ((240, 217, 181), (181, 136, 99)),   # Standard Wood / Brown
    ((238, 238, 210), (118, 150, 86)),   # Chess.com Classic Green
    ((222, 227, 230), (140, 162, 173)),  # Lichess Blue/Grey
    ((196, 68, 64), (54, 54, 54)),       # Crimson / Charcoal grid style
]

HIGHLIGHT_TINTS = [
    None, None, None, None,              # Majority of squares unhighlighted
    (246, 246, 105),                     # Yellow last-move highlight
    (186, 202, 68),                      # Olive-yellow highlight
    (225, 175, 110),                     # Warm amber/gold highlight
]


def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def download_sprites(sprites_dir: Path) -> dict[str, list[Image.Image]]:
    sprites_dir.mkdir(parents=True, exist_ok=True)
    loaded: dict[str, list[Image.Image]] = {p: [] for p in PIECES}

    for piece in PIECES:
        code = piece.lower()
        neo_path = sprites_dir / f"neo_{piece}.png"
        if not neo_path.exists():
            try:
                req = urllib.request.Request(
                    f"{NEO_BASE}/{code}.png",
                    headers={"User-Agent": "Mozilla/5.0"},
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    neo_path.write_bytes(resp.read())
            except Exception as e:
                print(f"Warning: could not download Neo {piece}: {e}")

        if neo_path.exists():
            loaded[piece].append(Image.open(neo_path).convert("RGBA"))

        classic_lower = sprites_dir / f"classic_{piece}.png"
        classic_upper = sprites_dir / f"classic_{piece.upper()}.png"
        classic_file = classic_upper if classic_upper.exists() else classic_lower

        if not classic_file.exists():
            try:
                req = urllib.request.Request(
                    f"{CLASSIC_BASE}/{code}.png",
                    headers={"User-Agent": "Mozilla/5.0"},
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    classic_lower.write_bytes(resp.read())
                    classic_file = classic_lower
            except Exception as e:
                print(f"Warning: could not download Classic {piece}: {e}")

        if classic_file.exists():
            loaded[piece].append(Image.open(classic_file).convert("RGBA"))

        for tag, url_base in [("bases", BASES_BASE), ("icysea", ICY_SEA_BASE)]:
            sp = sprites_dir / f"{tag}_{piece}.png"
            if not sp.exists():
                try:
                    req = urllib.request.Request(f"{url_base}/{code}.png", headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=10) as r:
                        sp.write_bytes(r.read())
                except Exception as e:
                    print(f"Warning: could not download {tag} {piece}: {e}")
            if sp.exists():
                loaded[piece].append(Image.open(sp).convert("RGBA"))
        cb_path = sprites_dir / f"{piece}.png"
        if cb_path.exists():
            loaded[piece].append(Image.open(cb_path).convert("RGBA"))

    missing = [p for p, imgs in loaded.items() if not imgs]
    if missing:
        raise RuntimeError(f"Missing piece sprites for: {missing}. Check internet connection.")

    counts = {p: len(imgs) for p, imgs in loaded.items()}
    print("Loaded sprite variants per piece:", counts)
    return loaded


def render_tile(
    label: str,
    sprites: dict[str, list[Image.Image]],
    rng: random.Random,
    size: int = 64,
) -> Image.Image:
    light_rgb, dark_rgb = rng.choice(BOARD_THEMES)
    base_rgb = light_rgb if rng.random() < 0.5 else dark_rgb

    tint = rng.choice(HIGHLIGHT_TINTS)
    if tint is not None:
        alpha = rng.uniform(0.42, 0.68)
        base_rgb = tuple(int(base_rgb[i] * (1 - alpha) + tint[i] * alpha) for i in range(3))

    jitter = rng.randint(-7, 7)
    bg = tuple(max(0, min(255, c + jitter)) for c in base_rgb)
    tile = Image.new("RGBA", (size, size), (*bg, 255))

    # Subtle bottom-edge crown bleed (lighter than before so wP/wK stay sharp)
    if rng.random() < 0.15:
        bleed_piece = rng.choice(PIECES)
        bleed_sprite = rng.choice(sprites[bleed_piece])
        bleed_size = int(size * rng.uniform(0.76, 0.90))
        bleed_img = bleed_sprite.resize((bleed_size, bleed_size), Image.Resampling.LANCZOS)
        top_slice = bleed_img.crop((0, 0, bleed_size, int(bleed_size * 0.24)))
        bx = (size - bleed_size) // 2 + rng.randint(-3, 3)
        by = size - int(bleed_size * 0.16)
        tile.alpha_composite(top_slice, (bx, by))

    if rng.random() < 0.25:
        draw = ImageDraw.Draw(tile)
        coord_char = rng.choice(list("12345678abcdefgh"))
        coord_color = dark_rgb if base_rgb == light_rgb else light_rgb
        pos = (3, 1) if coord_char.isdigit() else (size - 10, size - 13)
        draw.text(pos, coord_char, fill=(*coord_color, 230))

    if label != "empty":
        sprite = rng.choice(sprites[label])
        scale = rng.uniform(0.76, 0.96)
        target = int(size * scale)
        piece_img = sprite.resize((target, target), Image.Resampling.LANCZOS)

        if rng.random() < 0.55:
            piece_img = ImageEnhance.Contrast(piece_img).enhance(rng.uniform(0.86, 1.24))
            piece_img = ImageEnhance.Brightness(piece_img).enhance(rng.uniform(0.88, 1.15))

        max_shift = 4
        dx = rng.randint(-max_shift, max_shift)
        dy = rng.randint(-max_shift, max_shift)
        px = (size - target) // 2 + dx
        py = (size - target) // 2 + dy

        shadow = Image.new("RGBA", piece_img.size, (0, 0, 0, 0))
        alpha_mask = piece_img.split()[3]
        shadow.paste((0, 0, 0, 55), mask=alpha_mask)
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=1.2))
        tile.alpha_composite(shadow, (px, py + 2))
        tile.alpha_composite(piece_img, (px, py))

    if rng.random() < 0.25:
        draw_border = ImageDraw.Draw(tile)
        border_col = rng.choice([(218, 198, 122, 220), (160, 145, 110, 180), (70, 70, 70, 180)])
        draw_border.rectangle([0, 0, size - 1, size - 1], outline=border_col, width=1)

    out = tile.convert("RGB")
    if rng.random() < 0.30:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.5)))
    return out


def deduplicate_splits(out_dir: Path, sprites, rng, size: int = 64, max_attempts: int = 200) -> None:
    train_hashes: set[str] = set()
    val_hashes: set[str] = set()

    for cls_dir in sorted((out_dir / "train").iterdir()):
        if not cls_dir.is_dir():
            continue
        for img_path in sorted(cls_dir.glob("*.png")):
            h = file_md5(img_path)
            if h in train_hashes:
                img_path.unlink()
            else:
                train_hashes.add(h)

    for val_cls_dir in sorted((out_dir / "val").iterdir()):
        if not val_cls_dir.is_dir():
            continue
        cls_name = val_cls_dir.name
        target_count = sum(1 for _ in val_cls_dir.glob("*.png"))
        kept = []
        for img_path in sorted(val_cls_dir.glob("*.png")):
            h = file_md5(img_path)
            if h in train_hashes or h in val_hashes:
                img_path.unlink()
            else:
                val_hashes.add(h)
                kept.append(img_path)

        idx = 0
        attempts = 0
        while len(kept) < target_count and attempts < max_attempts:
            attempts += 1
            candidate = render_tile(cls_name, sprites, rng, size=size)
            while (val_cls_dir / f"{cls_name}_dedup_{idx:04d}.png").exists():
                idx += 1
            out_path = val_cls_dir / f"{cls_name}_dedup_{idx:04d}.png"
            candidate.save(out_path)
            h = file_md5(out_path)
            if h in train_hashes or h in val_hashes:
                out_path.unlink()
            else:
                val_hashes.add(h)
                kept.append(out_path)
                idx += 1

    overlap = len(train_hashes & val_hashes)
    print(f"Deduplication complete. Train/Val MD5 overlap: {overlap}")


def build_dataset(out_dir: Path = Path("dataset"), per_class: int = 450, seed: int = 42) -> None:
    rng = random.Random(seed)
    sprites = download_sprites(Path("assets/pieces"))

    for split, count in [("train", int(per_class * 0.8)), ("val", int(per_class * 0.2))]:
        for cls in CLASSES:
            cls_dir = out_dir / split / cls
            cls_dir.mkdir(parents=True, exist_ok=True)
            for f in cls_dir.glob("*.png"):
                f.unlink()
            for i in range(count):
                img = render_tile(cls, sprites, rng, size=64)
                img.save(cls_dir / f"{cls}_{i:04d}.png")

    deduplicate_splits(out_dir, sprites, rng, size=64)
    print(f"Generated multi-theme dataset in '{out_dir}' ({per_class} images/class).")


if __name__ == "__main__":
    build_dataset()