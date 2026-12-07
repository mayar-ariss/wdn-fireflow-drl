"""pump_max_delta = 0.0 must FREEZE the actuator, not disable the constraint.

Semantics: 0.0 = freeze (only hold and the current value pass), negative =
disabled. A ``delta_limit > 0`` gate would make 0.0 silently disable the
constraint and leave every pump head fully open.
"""
from pathlib import Path

import numpy as np
import pytest


def test_delta_zero_freezes_pumps():
    cat_path = Path("data/networks/morganfield/specs/multi_discrete/action_catalog_md.json")
    if not cat_path.exists():
        pytest.skip("morganfield MD catalog not generated")
    from wds.envs.catalog import (
        ACTUATOR_TYPE_PUMP,
        MultiDiscreteActionCatalog,
    )
    from wds.envs.mask import MultiDiscreteMasker

    cat = MultiDiscreteActionCatalog.from_json(str(cat_path))
    # pumps at design speed 1.0; valves at an arbitrary on-grid setting
    cur = np.array(
        [1.0 if int(t) == ACTUATOR_TYPE_PUMP else 20.0 for t in cat.actuator_types],
        dtype=np.float64,
    )
    m = MultiDiscreteMasker(cat, dict(
        enabled=True, pump_max_delta=0.0, valve_max_delta=5.5,
        pump_dwell_steps=3, valve_dwell_steps=3,
        emergency_bypass_head_m=14.0, emergency_delta_multiplier=1.0,
    ))
    m.reset(cur)
    mask = m.apply(cur)
    pumps = [k for k, t in enumerate(cat.actuator_types)
             if int(t) == ACTUATOR_TYPE_PUMP]
    assert pumps, "no pumps in the catalog"
    for k in pumps:
        allowed = int(mask[k].sum())
        assert allowed <= 2, (
            f"pump head {k} has {allowed} allowed levels under delta 0.0 — "
            f"the freeze semantics regressed (0.0 must not disable the constraint)"
        )
        assert bool(mask[k, 0]), "hold must always stay valid"
    # negative disables: every statically-valid level allowed again
    m2 = MultiDiscreteMasker(cat, dict(
        enabled=True, pump_max_delta=-1.0, valve_max_delta=-1.0,
        pump_dwell_steps=0, valve_dwell_steps=0,
        emergency_bypass_head_m=14.0, emergency_delta_multiplier=1.0,
    ))
    m2.reset(cur)
    mask2 = m2.apply(cur)
    static = cat.static_valid_mask()
    assert (mask2 == static).all(), "negative delta must disable the constraint"
