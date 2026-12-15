import json
from pathlib import Path
from fen_tools import save_verified_board_tiles

EXTS = [".png", ".jpg", ".jpeg", ".webp"]


def find_board_image(board_dir: Path, stem: str) -> Path | None:
    for ext in EXTS:
        p = board_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def main(
    fens_path: Path = Path("verified_fens.json"),
    board_dir: Path = Path("board image"),
    out_root: Path = Path("real_tiles"),
    tile_size: int = 64,
) -> None:
    if not fens_path.exists():
        print(f"Missing {fens_path}")
        return

    data = json.loads(fens_path.read_text(encoding='utf-8-sig'))
    if not data:
        print("verified_fens.json is empty. Add 'board_stem': 'FEN...' entries first.")
        return

    total_tiles = 0
    exported_boards = 0
    for stem, fen in data.items():
        if not fen or not str(fen).strip():
            continue
        img_path = find_board_image(board_dir, stem)
        if img_path is None:
            print(f"[SKIP] No image found in '{board_dir}' for '{stem}'")
            continue
        n = save_verified_board_tiles(img_path, str(fen), out_root=out_root, tile_size=tile_size)
        total_tiles += n
        exported_boards += 1
        print(f"[OK] {img_path.name} -> {n} tiles saved under {out_root / stem}")

    print(f"\nExported {total_tiles} tiles across {exported_boards} verified board(s).")


if __name__ == "__main__":
    main()
