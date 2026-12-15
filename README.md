# Chess FEN CNN (Board-Level Real + Synthetic Pipeline)

A PyTorch pipeline for converting chess board screenshots into FEN strings using square-level classification, king-count post-processing (`fix_kings`), and leak-free board-level cross-validation.

## Key Engineering Choices
- **Board-level train/validation splits (`board_splits.py`, `rebuild_folds_no13.py`):** Splits by whole board rather than individual tiles so tiles from the same screenshot never leak across train and validation sets.
- **Consistent tile extraction (`fen_tools.py`):** Crops board squares and resizes tiles to a fixed resolution (`64x64`) using `cv2.INTER_AREA` across dataset export, training, and inference.
- **King deduplication (`fix_kings`):** Enforces at most one `wK` and one `bK` per board by keeping the highest-probability detection and reassigning duplicates to the next best class.
- **Oversampling & regularization (`train_fold.py`):** Oversamples verified real training tiles (`6x`) alongside synthetic tiles with mild color/affine jitter (no flips) and `label_smoothing=0.1`.

## Cross-Validation Results & Known Edge Cases
Evaluated across 23 verified boards (1,472 held-out tiles) using board-grouped folds:
- **Fold 1 (6 held-out boards):** **99.74%** (383/384 tiles)
- **Fold 2 (6 held-out boards):** **100.00%** (384/384 tiles)
- **Fold 3 (5 held-out boards):** **100.00%** (320/320 tiles)
- **Known Edge Case:** `board13` (tall cartoon piece art with non-standard screenshot framing) is parked for future work.

## Quick Start
1. Generate candidate FENs and Lichess editor verification links:
   `python run_fen_check.py`
2. Validate ground-truth FENs and export 64 tiles per board to `real_tiles/`:
   `python check_verified_fens.py`
   `python export_verified_tiles.py`
3. Build board-grouped folds and train a fold:
   `python rebuild_folds_no13.py`
   `python train_fold.py --fold 1 --oversample 6 --epochs 15`
