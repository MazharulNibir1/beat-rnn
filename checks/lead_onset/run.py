"""Exploratory: extension B's fine onset test (posthoc/onset_mean_input.py, unchanged) applied to the REPRODUCTION's 12 matched networks."""
import sys, torch
from pathlib import Path
R=Path(__file__).resolve().parents[2]; sys.path[:0]=[str(R/"extensions/B_robustness"),str(R/"extensions/B_robustness/posthoc"),str(R)]
import onset_mean_input as M
seeds=[int(s) for s in sys.argv[1].split(",")]; clean="clean" in sys.argv
def load(path,which,**k):
    c=torch.load(R/"results/rnn/train_adam/checkpoint.pt",map_location="cuda",weights_only=False)
    return {k:v[seeds].double() for k,v in c["matched"].items()},{},None,seeds
M.trainer.load=load; M.HERE=Path(__file__).resolve().parent/f"part{seeds[0]}"; (M.HERE/"results/posthoc").mkdir(parents=True,exist_ok=True)
M.main("EI-RNN",clean)
