import sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
REPRO = HERE.parents[1]
if str(REPRO) not in sys.path:
    sys.path.insert(0, str(REPRO))       # the reproduction package `beatrnn` is imported, never edited
