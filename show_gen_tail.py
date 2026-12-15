from pathlib import Path; lines = Path('generate_data.py').read_text(encoding='utf-8').splitlines(); print('\n'.join(f'{i+1}: {l}' for i, l in enumerate(lines[60:], start=60)))
