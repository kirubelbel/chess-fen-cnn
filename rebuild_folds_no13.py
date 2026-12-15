import json
from pathlib import Path
from board_splits import ALL_24_BOARDS, build_4_folds

real_tiles_root = Path("real_tiles")
present = [d.name for d in real_tiles_root.iterdir() if d.is_dir()] if real_tiles_root.exists() else []
boards = [b for b in ALL_24_BOARDS if b in present and b != "board13"] + sorted(
    [b for b in present if b not in ALL_24_BOARDS and b != "board13"]
)

folds = build_4_folds(boards, seed=42, pinned_fold0=("board15", "board18"))
Path("board_folds.json").write_text(json.dumps(folds, indent=2) + "\n", encoding="utf-8")

print(f"Built folds for {len(boards)} active boards (excluding board13):\n")
for i, f in enumerate(folds):
    print(f"  Fold {i}: val ({len(f['val'])}) = {f['val']} | train ({len(f['train'])}) boards")
