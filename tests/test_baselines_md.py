"""Tests for multi-discrete baseline policies."""
from __future__ import annotations

import pytest

from scripts.eval_baselines import aggregate_baseline_results

# =============================================================================
# Aggregation tests
# =============================================================================


class TestAggregation:
    def test_aggregate_handles_convergence_failures(self):
        """Convergence failures should be separated in aggregation."""
        # Only the keys aggregate_baseline_results reads (a failed row: convergence_failure, episode_return).
        ok = {
            "tier": 1, "episode_return": -5.0, "episode_length": 10, "violation_steps": 2,
            "fire_ratio": 0.9, "min_pressure_m": 30.0, "tank_min_frac": 0.3,
            "convergence_failure": False, "deficit_auc": 10.0,
            "actuators_changed_per_step": 3.0,
        }
        results = [ok, {**ok, "episode_return": -100.0, "convergence_failure": True}]

        agg = aggregate_baseline_results(results)
        assert agg["n_episodes"] == 2
        assert agg["n_convergence_failures"] == 1
        assert agg["n_valid_episodes"] == 1
        assert agg["mean_actions_changed_per_step"] == 3.0
        assert agg["violation_mean"] == pytest.approx(0.2)
        assert agg["return_mean"] == pytest.approx(-5.0)
        assert agg["per_tier"][1]["n_episodes"] == 1


def test_static_baselines_skip_levels_the_catalog_screen_removed(tmp_path):
    """The top level can be screened out; picking it anyway stops the whole baseline run."""
    import wntr

    from tests.test_derived_specs import _model
    from wds.envs.catalog import MultiDiscreteActionCatalog, make_max_action, make_posture_action

    inp = tmp_path / "m.inp"
    wntr.network.write_inpfile(_model(), str(inp))
    catalog = MultiDiscreteActionCatalog.build(str(inp), pump_levels=[0.9, 0.95, 1.0],
                                               prv_setpoints_by_id={"V": [15.0, 17.5, 20.0, 22.5]})
    catalog.valid_mask[0, 3] = catalog.valid_mask[1, 1] = catalog.valid_mask[1, 4] = False
    values = lambda a: [c["value"] for c in catalog.decode(a)]      # noqa: E731
    assert values(make_max_action(catalog)) == [0.95, 20.0]
    assert values(make_posture_action(catalog, inp, -5.0)) == [0.95, 17.5]      # 15 m is gone


@pytest.mark.parametrize("stubbed", [False, True])
def test_sampling_labels(tiny_cfg, tmp_path, monkeypatch, stubbed):
    """A death is a hydraulic collapse under do-nothing, a rescue one that the posture survives; a solver
    failure is neither. Unstubbed, the days are played on the catalog the config names."""
    import shutil

    import yaml

    from scripts.data import compute_scenario_baselines as labeller
    from wds.scenarios.library import load_scenarios, load_stamped, scenario_list_hash

    corpus = shutil.copy(tiny_cfg["scenarios"]["train_path"], tmp_path / "scenarios.jsonl")
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump({**tiny_cfg, "scenarios": {"train_path": str(corpus)}}))
    dead, ok, crash = "terminate_below_m", "horizon", "pda_failure"
    ends = {"do_nothing": [ok, dead, dead, dead, crash, ok], "static_posture": [ok, ok, dead, crash, ok, ok]}
    if stubbed:
        monkeypatch.setattr(labeller, "evaluate_policy", lambda cfg, name, scenarios, workers: [
            {"scenario_id": s.scenario_id, "episode_return": 0.0,
             "termination_reason": ends[name][int(s.scenario_id[-1])]} for s in scenarios])
    labeller.main(["--config", str(tmp_path / "cfg.yaml"), "--workers", "1"])
    labels = load_stamped(tmp_path / "scenario_labels.json", scenario_list_hash(load_scenarios(corpus)))["scenarios"]
    died = [int(s[-1]) for s, lab in labels.items() if lab["died"]]
    rescued = [int(s[-1]) for s, lab in labels.items() if lab["rescuable"]]
    assert (died, rescued) == (([1, 2, 3], [1]) if stubbed else ([1, 3], []))     # day 5 burns from step 5: never

    # the trainer takes them under other reward weights, not under another rule for who dies
    from scripts.train_common import sample_train_scenarios

    env, specs = tiny_cfg["env"], load_scenarios(corpus)
    cfg = {**tiny_cfg, "scenarios": {"train_path": str(corpus), "sampling": {
        "labels_path": str(tmp_path / "scenario_labels.json"), "oversample": "died", "oversample_weight": 3}}}
    for charge in (25.0, 30.0):
        slots = sample_train_scenarios({**cfg, "env": {**env, "absorbing_charge_per_step": charge}}, specs)
        assert len(slots) == 6 + 2 * len(died)
    with pytest.raises(ValueError, match="another terminate_below_m:"):
        sample_train_scenarios({**cfg, "env": {**env, "terminate_below_m": 10.0}}, specs)


def test_one_value_has_no_interval():
    import numpy as np

    from scripts.paired_stats import mean_ci

    mean, lo, hi = mean_ci([3.0])
    assert mean == 3.0 and np.isnan([lo, hi]).all()
