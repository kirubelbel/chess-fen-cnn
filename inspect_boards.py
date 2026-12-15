from pathlib import Path; from PIL import Image; [print(f, Image.open(Path('board image') / f).size) for f in ['board10.png', 'board12.png', 'board22.png']]
