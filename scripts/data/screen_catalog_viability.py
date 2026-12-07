"""Per-level viability screen for MD action catalogs.

For every actuator head and every legal non-hold level, apply THAT level alone
(everything else held) from the design initial state at t=0, one hydraulic
step, no fire. A level is LETHAL if the episode terminates or the min service
pressure falls below MIN_SAFE_M. Lethal levels are pruned from the catalog
(valid_mask flipped; catalog regenerated through the same builder so hashes and
nvec stay consistent).

Rationale: grid rules cannot predict lethality. An actuator-write defect can
make most of a ladder an instant death, and a single -2.5 m trim on a PRV that
regulates a trunk rather than a zone can collapse the network --
"design-centred" is not "safe". This screen is the guard that catches both
classes.

The design setpoint itself is never pruned; if it fails the screen the script
aborts loudly (that would mean the design state is not reproducible).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.data.build_catalog_v11 import NETWORKS, apply_lethal, screen  # noqa: E402
from wds.envs.catalog import MultiDiscreteActionCatalog  # noqa: E402


if __name__ == "__main__":
    for net in NETWORKS:
        p = ROOT / "data" / "networks" / net / "specs" / "multi_discrete" / "action_catalog_md.json"
        catalog = MultiDiscreteActionCatalog.from_json(str(p))
        lethal = screen(net, catalog)
        n_flipped = apply_lethal(catalog, lethal)
        p.with_suffix(".json.pre_screen").write_text(p.read_text())
        p.write_text(json.dumps(catalog.to_catalog_json(), indent=2, sort_keys=True))
        kept = int(catalog.valid_mask[:, 1:].sum())
        print(f"{net}: pruned {n_flipped} lethal levels, kept {kept} safe levels")
        for aid, val, minp in lethal:
            print(f"    LETHAL {aid} = {val} (min_p {minp:.1f})")
    print("SCREEN OK")
