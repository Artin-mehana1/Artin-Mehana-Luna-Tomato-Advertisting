"""Ruajtja/leximi i zgjidhjeve (JSON) dhe verifikimi me vlerësuesin zyrtar."""
import json
from pathlib import Path

import numpy as np

CHALLENGE = "spoc-4-luna-tomato-advertising"
PROBLEM = "tie-breaker"


def evaluate(udp, x):
    """(objektivi, numri i anijeve, mse, e vlefshme?) sipas udp.fitness."""
    obj, n, mse = udp.fitness(np.asarray(x, dtype=float), postprocess=True)
    return float(obj[0]), int(n), float(mse), bool(mse <= udp.mse_thresh)


def save_solution(path, x, udp, extra=None):
    obj, n, mse, ok = evaluate(udp, x)
    payload = {
        "challenge": CHALLENGE,
        "problem": PROBLEM,
        "objective": obj,
        "num_spacecraft": n,
        "mse": mse,
        "feasible": ok,
        "decision_vector": [float(v) for v in x],
    }
    if extra:
        payload["meta"] = extra
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return payload


def load_solution(path):
    d = json.loads(Path(path).read_text())
    return np.array(d["decision_vector"], dtype=float), d
