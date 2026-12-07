import json
from pathlib import Path

import pytest

_CATALOG = Path("data/networks/morganfield/specs/action_catalog.json")

pytestmark = pytest.mark.skipif(
    not _CATALOG.exists(),
    reason=(
        "morganfield specs not yet generated — run the salhab_data pipeline "
        "and scripts/data/onboard_network.py first"
    ),
)


def test_action_catalog_semantics_export():
    act = json.loads(_CATALOG.read_text())
    assert "mask_semantics" in act
    semantics = act["mask_semantics"]
    assert semantics["state_dependent"] is True
    assert semantics["fallback_if_all_invalid"] == "noop"
