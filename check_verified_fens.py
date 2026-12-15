import json
from pathlib import Path
from fen_tools import fen_to_labels


def main(json_path: Path = Path("verified_fens.json")) -> None:
    data = json.loads(json_path.read_text(encoding="utf-8-sig"))
    print(f"Checking {len(data)} entries in {json_path}:\n")
    for stem, fen in data.items():
        try:
            labels = fen_to_labels(fen)
            wk = labels.count("wK")
            bk = labels.count("bK")
            occ = sum(1 for x in labels if x != "empty")
            king_status = "OK" if (wk == 1 and bk == 1) else f"KINGS wK={wk},bK={bk}"
            print(f"  {stem:12s} | occ={occ:2d} | {king_status}")
        except Exception as e:
            print(f"  {stem:12s} | INVALID FEN: {e}")


if __name__ == "__main__":
    main()
