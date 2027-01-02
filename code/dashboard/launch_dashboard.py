from pathlib import Path
import sys,webbrowser
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reproduce import index,locate
webbrowser.open(index((locate()/'panel.csv').is_file()).as_uri())
