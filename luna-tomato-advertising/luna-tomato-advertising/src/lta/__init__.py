"""Luna Tomato Advertising (SpOC 4, tie-breaker) — zgjidhës në Python."""
from pathlib import Path

try:  # heyoka është i nevojshëm vetëm për integrimin e orbitave, jo për fitness
    import heyoka  # noqa: F401
except ImportError:
    from ._heyoka_stub import install

    install()

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "spoc4" / "cmc"
SOLUTIONS_DIR = ROOT / "solutions"
RESULTS_DIR = ROOT / "results"


def load_udp():
    """Kthen instancën zyrtare `udp` të ESA-s (ngarkon databazat nga data/spoc4/cmc)."""
    from .official_udp import udp

    return udp
