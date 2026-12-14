import sys
from pathlib import Path

import numpy as np
import pytest

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "src"))


@pytest.fixture(scope="session")
def fixed_test_set():
    d = np.load(LAB / "fixtures" / "test_1000.npz")
    return d["images"].astype(np.float32) / 255.0, d["labels"]


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from service.main import app

    log = tmp_path / "requests.jsonl"
    monkeypatch.setenv("LOG_PATH", str(log))
    with TestClient(app) as c:  # "with" runs the startup (model load)
        c.log_path = log
        yield c
