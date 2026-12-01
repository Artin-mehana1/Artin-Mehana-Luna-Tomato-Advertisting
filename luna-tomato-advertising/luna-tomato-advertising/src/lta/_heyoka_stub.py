"""
Zëvendësues minimal për `heyoka` (përdoret vetëm nëse heyoka NUK është i instaluar).

Në `official_udp.py`, heyoka përdoret vetëm për integrimin numerik të orbitave CR3BP
(`propagate_orbit`, `plot_orbits`). Funksioni `fitness` NUK e përdor. Prandaj, për
vlerësim dhe optimizim mjafton ky stub, që e lë të ekzekutohet konstruktori i UDP.

Nëse dëshiron `plot_orbits`, instalo heyoka-n e vërtetë:  pip install heyoka
"""
import sys
import types

import numpy as np


class _Expr:
    """Shprehje formale që mbështet aritmetikën, por nuk llogarit asgjë."""

    def _op(self, *args):
        if args and isinstance(args[0], np.ndarray):
            return NotImplemented  # lejo që numpy ta trajtojë element-për-element
        return _Expr()

    __add__ = __radd__ = __sub__ = __rsub__ = _op
    __mul__ = __rmul__ = __truediv__ = __rtruediv__ = _op
    __pow__ = __rpow__ = __neg__ = _op


class _Par:
    def __getitem__(self, _):
        return _Expr()


class _TaylorAdaptive:
    def __init__(self, *args, **kwargs):
        self.pars = [0.0]
        self.state = [0.0] * 6
        self.time = 0.0

    def propagate_grid(self, *args, **kwargs):
        raise RuntimeError("Integrimi kërkon paketën e vërtetë `heyoka` (pip install heyoka).")


def install():
    module = types.ModuleType("heyoka")
    module.make_vars = lambda *names: [_Expr() for _ in names]
    module.par = _Par()
    module.sqrt = lambda _x: _Expr()
    module.t_event = lambda *a, **k: None
    module.taylor_adaptive = _TaylorAdaptive
    module.event_direction = types.SimpleNamespace(positive=1)
    module.__is_stub__ = True
    sys.modules["heyoka"] = module
