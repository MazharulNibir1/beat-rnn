"""Synchronization-continuation task (paper Methods, "Synchronization and continuation task")."""
from dataclasses import dataclass

import torch

FREQS_HZ = (2, 3, 4, 5, 6, 7, 8)


def cue_for_period(period_ms):
    """I_cc = 100 / period: 2 Hz -> 0.2, 8 Hz -> 0.8."""
    return 100.0 / period_ms


@dataclass
class TaskConfig:
    dt: float = 1.0             # ms
    onset_max: float = 100.0    # T_onset ~ Uniform(0, 100) ms
    sync_ms: float = 1000.0     # stimulus pulses are present for the first second
    total_ms: float = 2000.0    # cue and target last two seconds
    pulse_ms: float = 10.0
    freqs: tuple = FREQS_HZ


def make_batch(cfg, freq_hz, onset_ms):
    """Noise-free inputs, target and loss mask.

    freq_hz, onset_ms: tensors of any shape S. Returns
      u [T, *S, 2]  (context cue, stimulus), target [T, *S], mask [T, *S], with T = (onset_max + total)/dt.
    The target phase is measured from T_onset, so output peaks coincide with the pulses. (The paper prints
    cos(2 pi t / period) but also states that peaks are aligned with the tones.)
    Time after T_onset + total is masked out: trials have different onsets but share one tensor.
    """
    n = int(round((cfg.onset_max + cfg.total_ms) / cfg.dt))
    t = torch.arange(n, device=freq_hz.device, dtype=torch.float32) * cfg.dt
    t = t.view(-1, *([1] * freq_hz.dim())) - onset_ms          # time since onset
    period = 1000.0 / freq_hz
    on = t >= 0
    phase_ms = torch.remainder(t, period)
    stim = (on & (t <= cfg.sync_ms) & (phase_ms < cfg.pulse_ms)).float()
    cue = on.float() * cue_for_period(period)
    target = on.float() * 0.5 * (torch.cos(2 * torch.pi * t / period) + 1)
    mask = (t < cfg.total_ms).float()
    return torch.stack([cue, stim], -1), target, mask


def random_conditions(cfg, shape, gen, device):
    f = torch.tensor(cfg.freqs, device=device, dtype=torch.float32)
    i = torch.randint(len(cfg.freqs), shape, generator=gen, device=device)
    onset = torch.rand(shape, generator=gen, device=device) * cfg.onset_max
    return f[i], torch.floor(onset / cfg.dt) * cfg.dt
