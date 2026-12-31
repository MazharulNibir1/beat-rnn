import sys
from pathlib import Path
B = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(B), str(B.parents[1])]
