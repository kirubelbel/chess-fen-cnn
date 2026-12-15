import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

ALL_24_BOARDS = [
    "board", "board2", "board3", "board4", "board5", "board6",
    "board7", "board8", "board9", "board10", "boaed11", "board12",
    "board13", "board14", "board15", "board16", "board17", "board18",
    "board19", "board20", "board21", "board22", "board23", "board24",
]


def build_4_folds(
    available_boards: List[str],
    seed: int = 42,
    pinned_fold0: Tuple[str, str] = ("board13", "board15"),
) -> List[Dict[str, List[str]]]:
    """
    Creates 4 validation folds of ~6 boards each.
    Fold 0 pins board13 and board15 (when present) + 4 other boards.
    Remaining boards are shuffled deterministically into Folds 1..3.
    """
    boards = list(dict.fromkeys(available_boards))
    rng = random.Random(seed)

    fold0_val: List[str] = []
    for b in pinned_fold0:
        if b in boards:
            fold0_val.append(b)

    rest = [b for b in boards if b not in fold0_val]
    rng.shuffle(rest)

    needed_f0 = max(0, 6 - len(fold0_val))
    fold0_val.extend(rest[:needed_f0])
    remaining_for_folds = rest[needed_f0:]

    val_folds: List[List[str]] = [fold0_val]
    for i in range(3):
        val_folds.append(remaining_for_folds[i::3])

    folds: List[Dict[str, List[str]]] = []
    for val_set in val_folds:
        val_sorted = sorted(val_set)
        train_sorted = sorted([b for b in boards if b not in set(val_sorted)])
        assert set(train_sorted).isdisjoint(set(val_sorted)), "Board leakage detected!"
        folds.append({"train": train_sorted, "val": val_sorted})

    return folds


def collect_real_samples(
    real_tiles_root: Path,
    board_stems: List[str],
    class_to_idx: Dict[str, int],
    oversample: int = 1,
) -> List[Tuple[Path, int]]:
    samples: List[Tuple[Path, int]] = []
    exts = {".png", ".jpg", ".jpeg", ".webp"}

    for stem in board_stems:
        board_dir = real_tiles_root / stem
        if not board_dir.exists():
            continue
        for lbl_dir in board_dir.iterdir():
            if not lbl_dir.is_dir() or lbl_dir.name not in class_to_idx:
                continue
            cls_idx = class_to_idx[lbl_dir.name]
            for img_file in sorted(lbl_dir.iterdir()):
                if img_file.is_file() and img_file.suffix.lower() in exts:
                    for _ in range(oversample):
                        samples.append((img_file, cls_idx))

    return samples


def main(real_tiles_root: Path = Path("real_tiles"), out_json: Path = Path("board_folds.json")) -> None:
    present = [d.name for d in real_tiles_root.iterdir() if d.is_dir()] if real_tiles_root.exists() else []
    boards = [b for b in ALL_24_BOARDS if b in present] + sorted([b for b in present if b not in ALL_24_BOARDS])

    folds = build_4_folds(boards, seed=42)
    out_json.write_text(json.dumps(folds, indent=2) + "\n", encoding="utf-8")

    print(f"Found {len(boards)} board folders in '{real_tiles_root}'. Saved {out_json}:\n")
    for idx, f in enumerate(folds):
        print(f"  Fold {idx}: val ({len(f['val'])}) = {f['val']} | train ({len(f['train'])}) boards")


if __name__ == "__main__":
    main()
