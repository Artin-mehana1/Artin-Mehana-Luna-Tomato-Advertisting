import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import lta  # noqa: E402
from lta.model import FastModel  # noqa: E402


@pytest.fixture(scope="session")
def udp():
    return lta.load_udp()


@pytest.fixture(scope="session")
def model(udp):
    return FastModel(udp)
