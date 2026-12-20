"""compute_scenario_baselines labels a PDA solver failure undecidable, not a death."""
from __future__ import annotations


_INFO = {"band_fraction": 1.0, "band_deficit_m": 0.0, "service_min_pressure_m": 30.0,
         "tank_min_level_frac": 0.5, "service_violation_count": 0, "service_deficit_sum_m": 0.0,
         "fire_injected_total_lps": 0.0, "fire_flow_served_ratio": 1.0}


class _OneStepEnv:
    """Ends every episode on its first step with the scenario's own termination reason."""

    def reset(self, options):
        self.reason = options["scenario"]["reason"]
        return None, {}

    def step(self, action):
        return None, -1.0, False, True, {**_INFO, "termination_reason": self.reason}

    def close(self):
        pass


def test_pda_failure_is_neither_death_nor_survival(monkeypatch):
    import wds.envs.env as env_mod
    from scripts.data import compute_scenario_baselines as csb

    monkeypatch.setattr(env_mod, "make_env", lambda cfg, catalog: _OneStepEnv())
    chunk = [{"scenario_id": r, "horizon_steps": 288, "reason": r}
             for r in ("pda_failure", "terminate_below_m", "horizon")]
    got = {o["scenario_id"]: o["survived"] for o in csb._worker(("morganfield", "do_nothing", 0.0, chunk))}
    assert got == {"pda_failure": None, "terminate_below_m": False, "horizon": True}
