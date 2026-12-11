"""compute_scenario_baselines labels a PDA solver failure undecidable, not a death."""
from __future__ import annotations

from types import SimpleNamespace


class _OneStepEnv:
    """Ends every episode on its first step with the scenario's own termination reason."""

    def reset(self, options):
        self.reason = options["scenario"].reason
        return None, {}

    def step(self, action):
        return None, -1.0, False, True, {"termination_reason": self.reason}

    def close(self):
        pass


def test_pda_failure_is_neither_death_nor_survival(monkeypatch):
    import wds.envs.env as env_mod
    from scripts.data import compute_scenario_baselines as csb

    monkeypatch.setattr(env_mod, "make_env", lambda cfg, catalog: _OneStepEnv())
    chunk = [SimpleNamespace(scenario_id=r, horizon_steps=288, reason=r)
             for r in ("pda_failure", "terminate_below_m", "horizon")]
    got = {o["scenario_id"]: o["survived"] for o in csb._worker(("morganfield", "do_nothing", 0.0, chunk))}
    assert got == {"pda_failure": None, "terminate_below_m": False, "horizon": True}
