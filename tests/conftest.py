import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def device():
    if not torch.cuda.is_available():
        pytest.skip("these tests are meant to run on the GPU")
    return "cuda"
