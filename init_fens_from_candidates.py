import json
from pathlib import Path


def main(
    tsv_path: Path = Path("fen_candidates.tsv"),
    json_path: Path = Path("verified_fens.json"),
) -> None:
    existing = json.loads(json_path.read_text(encoding="utf-8-sig")) if json_path.exists() else {}
    merged = dict(existing)

    added = 0
    for line in tsv_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        stem, fen, _url, _warn = line.split("\t", 3)
        if stem not in merged or not merged[stem]:
            merged[stem] = fen
            added += 1

    json_path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    print(f"verified_fens.json now has {len(merged)} board entries ({added} newly populated from predictions).")


if __name__ == "__main__":
    main()
