from pathlib import Path
import os,sys
repo=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(repo))
inputs=Path(os.environ.get('GAMING_DATA',repo/'data')).expanduser().resolve()
if (inputs/'data').is_dir():inputs=inputs/'data'
if not (inputs/'panel.csv').is_file():raise SystemExit('Set GAMING_DATA to the shared transparency_202612 directory.')
