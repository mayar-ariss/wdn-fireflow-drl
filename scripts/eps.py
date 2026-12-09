"""EPS execution and scored-junction statistics. SI throughout.

* Statistics cover only the real ``J-*`` service junctions
  (:func:`real_junctions`); the rest are assembly flanges that serve nobody.
* The EPS never runs with ``duration = 0``: EPANET shuts the pumps at t=0 and
  detaches the network from its source, so :func:`run` always covers at least
  one full step.
"""
from __future__ import annotations

import os
import tempfile
from typing import Sequence

import numpy as np
import wntr

STEP_SECONDS = 300
"""Hydraulic/report timestep. Also the minimum EPS duration — see module docstring."""


SPLIT_PREFIXES = ("MA_", "MB_")
"""Mid-pipe split junctions a device installer creates when it installs a device.
Structural, demand-free, and on the wrong side of the device's own drop —
scoring them asks the design to hold the band across its own actuators."""


def real_junctions(wn) -> list[str]:
    """The real ``J-*`` service junctions, the nodes the band is scored on.

    Every other junction is an assembly flange (``I-Pump-*`` pump inlets, the
    ``MA_*``/``MB_*`` actuator splits) that serves nobody. Do not swap the name test
    for an elevation test: morganfield's flanges sit at ordinary elevations
    (105-144 m). Their 4.1 % of base demand is an artifact of
    ``demand.allocate_all_junctions``, not real load.
    """
    return [j for j in wn.junction_name_list
            if j.startswith("J-") and not j.startswith(SPLIT_PREFIXES)]


class _quiet_stdout:
    """Silence the EPANET toolkit's C-level output.

    The solver writes straight to file descriptor 1, so only an fd-level swap
    catches it; ``contextlib.redirect_stdout`` does not.
    """

    def __enter__(self):
        self._saved = os.dup(1)
        self._null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self._null, 1)
        return self

    def __exit__(self, *exc):
        os.dup2(self._saved, 1)
        os.close(self._null)
        os.close(self._saved)
        return False


def run(wn, hours: float = 24.0, prefix: str | None = None):
    """Run an EPS. ``hours`` is clamped so the run always covers >= one step."""
    duration = max(int(hours * 3600), STEP_SECONDS)
    wn.options.time.duration = duration
    wn.options.time.hydraulic_timestep = STEP_SECONDS
    wn.options.time.report_timestep = STEP_SECONDS
    pre = prefix or os.path.join(tempfile.gettempdir(), f"eps_{os.getpid()}")
    with _quiet_stdout():
        return wntr.sim.EpanetSimulator(wn).run_sim(file_prefix=pre)


DAY_STEPS = 24 * 3600 // STEP_SECONDS
"""Reporting steps in one day (288 at the 5-minute step)."""


def pressures(res, nodes: Sequence[str]) -> np.ndarray:
    """``(steps, len(nodes))`` gauge pressures in metres."""
    return res.node["pressure"].loc[:, list(nodes)].values


BAND_TOL_M = 1e-3
"""Tolerance the band is scored at, in metres — the scale EPANET resolves.

A design that puts a zone EXACTLY on the floor reports 24.999996 m about as often
as 25.000004 m, so a strict ``P < floor`` count reads a fraction of a percent of
"violations" that are float32 output noise. The figure scripts score the band at
this same tolerance, so they agree.
"""
