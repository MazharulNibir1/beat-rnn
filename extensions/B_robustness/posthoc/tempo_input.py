"""POST HOC. Tempo-keeping under the input the networks were trained with. Two checks that share no dynamics code with
results/lead_check/horn_noise_check.py:
  mean   streaming simulator, noise-free, with the mean of the clipped pulse-channel noise added as a constant (50 s)
  train  the training code's own forward pass with its input and state noise, 8 s of continuation
    python posthoc/tempo_input.py HORN matched
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(HERE / "posthoc")]
import numpy as np
import torch
from beatrnn.model import BatchedRNN, ModelConfig, add_input_noise
from beatrnn.task import TaskConfig, make_batch

from hornbeat import models, trainer
from hornbeat.analyse import CUES, clean, sync
from hornbeat.sim import Sim
from onset_mean_input import with_mean_input

WIN = [(0, 1), (1, 2), (2, 4), (4, 8), (10, 15), (45, 50)]


def spectral(o):
    if np.ptp(o) < 0.02:
        return np.nan
    z, n = (o - o.mean()) * np.hanning(len(o)), 2**17
    P, f = abs(np.fft.rfft(z, n)), np.fft.rfftfreq(n, 1e-3)
    k = (f > 1.2) & (f < 20)
    return 1000 / f[k][P[k].argmax()]


def ratio(o, win):
    return np.array([[[spectral(o[a * 1000:b * 1000, i, c]) * CUES[c] / 100 for a, b in win] for c in range(7)] for i in range(o.shape[1])])


arm, which = sys.argv[1:3]
p, F, _, seeds = trainer.load(HERE / f"results/final/{arm}/checkpoint.pt", which)
s = Sim(arm, with_mean_input(arm, p), F, 7)
sync(s, CUES)
R = dict(mean=ratio(s.run(50000), WIN))
del s
T, S = 9000, len(seeds)
flt = lambda d: {k: v.float() for k, v in d.items()}
u, _, _ = make_batch(TaskConfig(onset_max=0., total_ms=float(T)), torch.as_tensor(CUES * 10, dtype=torch.float32, device="cuda"), torch.zeros(7, device="cuda"))
g = torch.Generator(device="cuda").manual_seed(5)
u = add_input_noise(ModelConfig(), u[:, None].expand(T, S, 7, 2), g)
net = BatchedRNN(ModelConfig(), S, 7, T, "cuda", use_graph=False, train=False) if arm == "EI-RNN" else models.Net(arm, 500, S, 7, T, "cuda", flt(F), use_graph=False)
R["train"] = ratio(net.forward(flt(p), u, g).cpu().numpy()[1000:], WIN[:4])
(HERE / f"results/posthoc/input_{arm}_{which}.json").write_text(json.dumps(clean(dict(windows=WIN, ratio=R))))
print(arm, which, "right of 56:", {k: (abs(v - 1) < .1).sum((0, 1)).tolist() for k, v in R.items()}, "mean, 45-50 s by cue", (abs(R["mean"][..., -1] - 1) < .1).sum(0).tolist())
