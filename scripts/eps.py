"""EPS execution and scored-junction statistics. SI throughout.

The two reporting rules live in one place:

* statistics are restricted to real ``J-*`` service junctions
  (:func:`real_junctions`). Every other junction in these models is a valve- or
  pump-assembly flange that stays in the hydraulics but serves nobody; see that
  function for why an elevation test is NOT an equivalent rule, and why the demand
  those nodes appear to carry is a reallocation artifact;
* the EPS never runs with ``duration = 0``. EPANET's status iteration shuts
  pumps at t=0 ("Pump ... closed because cannot deliver head at 0:00:00",
  "System unbalanced"), detaching the network from its only source, so a fire
  snapshot measured that way reads served nodes as unserved. :func:`run`
  therefore always covers at least one full step.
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
    """The real ``J-*`` service junctions — the nodes the band is scored on.

    Everything else in these KYPIPE models is an ASSEMBLY FLANGE, not a service point.
    On morganfield the non-``J-`` junctions are exactly 5 ``I-Pump-*``, i.e. the
    inlet flanges of the pump assemblies that :func:`netprep.passive_model` strips
    (on other WDSRD models, also the air-valve and valve assembly flanges
    ``I-AV-*`` / ``O-AV-*`` / ``I-V-*``). Holding a service band at a pump's suction
    flange is not a meaningful requirement: on the bare model those five read -3.0 to
    -0.04 m because no pump feeds them.

    TWO THINGS ABOUT THIS RULE ARE EASY TO GET WRONG:

    * **Elevation is not a substitute for the name test.** Assembly flanges can sit
      at a fictitious elevation 0, but they need not: morganfield's 5 sit at
      105.0-144.3 m, ordinary elevations. An ELEVATION test therefore admits flanges
      into the scored set and lets a design optimise for nodes that serve nobody.
    * **They do carry demand** — 4.1 % of base demand on morganfield — which makes them
      look like real load. That is an artifact of ``demand.allocate_all_junctions:
      true``, which reallocates demand by pipe LENGTH across every junction in the
      model without distinguishing service points from flanges. It is not evidence
      that these nodes serve anyone.

    The installer's own split junctions (:data:`SPLIT_PREFIXES`) never carry a ``J-``
    name, so the one test covers both exclusions.
    """
    return [j for j in wn.junction_name_list
            if j.startswith("J-") and not j.startswith(SPLIT_PREFIXES)]


class _quiet_stdout:
    """Silence the EPANET toolkit's C-level chatter.

    The solver writes its report banner straight to file descriptor 1, so
    ``contextlib.redirect_stdout`` does not catch it; only an fd-level swap
    does. Thousands of "Maximum Trials" lines otherwise bury the design log.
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
