"""Write per-scenario severity and the conveyance label for a corpus split.

    python scripts/data/label_scenario_severity.py -n morganfield
    python scripts/data/label_scenario_severity.py -n morganfield --split eval --margin 1.5

Writes ``data/networks/<net>/scenarios/<split>/scenario_severity.json``:

    {"capacity": {...}, "margin": 1.0,
     "scenarios": {"eval_00000": {"tier": 2, "peak_draw_lps": 94.6,
                                  "supply_ratio": 2.81, "conveyance_limited": false, ...}}}

TWO THINGS IT PRODUCES, and they answer different questions.

**Continuous severity** (``peak_draw_lps``). Tier caps burning nodes, and a fire
knocked down before its front reaches the cap burns fewer, so a tier spans a
range of actual draw. This is the quantity to report beside the tier.

**A conveyance label** (``conveyance_limited``). Controller-independent by
construction: it compares integrated demand over the burn window against usable
storage plus source supply over the same window, and needs no hydraulic solve at
all. Deliberately NOT ``rescuable``, which is defined by a posture succeeding --
the learnable prize is the gap between a posture and a better policy, so
filtering on it deletes what the benchmark exists to measure.

ON THE SHIPPED MORGANFIELD DESIGN the label is EMPTY: no scenario of any split
is volume-infeasible, so a scenario that collapses fails on HEAD, not on VOLUME,
and excluding volume-infeasible scenarios removes nothing. That is a property of
the design, not a defect in the label, and it is why the exclusion switch
defaults OFF.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.common import NETWORKS, _guard_network_path        # noqa: E402
from wds.scenarios.library import load_scenarios                # noqa: E402
from wds.scenarios.severity import conveyance_labels            # noqa: E402


def label_split(net: str, split: str, margin: float, write: bool = True) -> dict:
    root = _ROOT / "data" / "networks" / net / "scenarios" / split
    _guard_network_path(root, "scenarios root")
    inp = _ROOT / "data" / "networks" / net / f"{net}.inp"
    _guard_network_path(inp, "network model")

    specs = load_scenarios(root)
    if not specs:
        raise SystemExit(f"no scenarios at {root}")
    out = conveyance_labels(specs, inp, margin=margin)
    out["network"] = net
    out["split"] = split
    out["n_scenarios"] = len(specs)

    S = out["scenarios"]
    flagged = [s for s, r in S.items() if r["conveyance_limited"]]
    ratios = sorted(r["supply_ratio"] for r in S.values())
    peaks = sorted(r["peak_draw_lps"] for r in S.values())
    n = len(ratios)
    print(f"{net}/{split}: {n} scenarios")
    print(f"  capacity            : {out['capacity']}")
    print(f"  peak draw L/s       : min {peaks[0]:.1f}  median {peaks[n // 2]:.1f}  max {peaks[-1]:.1f}")
    print(f"  volume supply ratio : min {ratios[0]:.2f}  median {ratios[n // 2]:.2f}  max {ratios[-1]:.2f}")
    print(f"  conveyance_limited  : {len(flagged)} at margin {margin}")

    if write:
        p = root / "scenario_severity.json"
        p.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"  wrote {p}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--network", default="morganfield", choices=sorted(NETWORKS))
    ap.add_argument("--split", default="all", choices=["all", "train", "eval", "stress"])
    ap.add_argument("--margin", type=float, default=1.0,
                    help="conveyance_limited when available volume < margin * required. "
                         "1.0 is the only value that is a CERTIFICATE; above it the "
                         "label is a heuristic, since supply does exceed demand there.")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    splits = ["train", "eval", "stress"] if a.split == "all" else [a.split]
    for sp in splits:
        if not (_ROOT / "data" / "networks" / a.network / "scenarios" / sp).is_dir():
            print(f"{a.network}/{sp}: absent, skipped")
            continue
        label_split(a.network, sp, a.margin, write=not a.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
