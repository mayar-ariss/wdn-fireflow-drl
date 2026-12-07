"""Figure 3's scenario grid is a REPRODUCIBLE read of the shipped corpus.

``figures/fig3/make_fig3.py`` draws three real scenarios from
``data/networks/<net>/scenarios/eval/scenarios.jsonl`` — one row per network, columns
= severity tiers — and its whole claim is that nothing is synthesised: the panels
are corpus records, chosen by a rule that anyone can re-run.

What these tests protect:

* the selection is DETERMINISTIC and still lands on the scenarios the shipped
  ``fig_corpus.png`` was rendered from (a regenerated corpus is allowed to move them,
  and this test is where that shows up);
* each row's three tiers really do share ONE ignition junction, hit the caps
  ``TIER_CAPS``, and NEST — tier 1's burning set inside tier 2's inside tier 3's.
  The nesting is not cosmetic: the generator keeps the ``max_affected_nodes``
  NEAREST burnable junctions, so it is the model, and the figure's shared window
  is only honest because of it;
* the FRONT RINGS the figure draws are the generator's own law. A ring of
  ``spread_rate_m_per_h / steps_per_hour x (ignite_step - start_step)`` metres
  must contain every junction that has caught by that step and no burning
  junction may fall outside its own ring;
* only ``J-*`` consumers burn, agreeing with the canonical rule
  (``consumer_junctions``);
* every burning junction of every tier falls inside the row's shared window;
* the output stem guards the deliverable: only the plain ``eval`` +
  shared-ignition + basemap run may write ``fig_corpus``, so a ``--set stress`` or
  ``--no-basemap`` diagnostic cannot clobber the shipped figure.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]

NETWORKS = ("morganfield",)

#: What ``figures/fig3/fig_corpus.png`` is rendered from. Refresh this
#: whenever the corpus is regenerated and the figure re-rendered -- the
#: selection is deterministic, so a change here means the FIGURE moved.
SHIPPED = {
    "morganfield": ("J-121", {1: "eval_00082", 2: "eval_00133", 3: "eval_00272"}),
}

#: Every burning junction draws the same 500 US gpm (`fire_flow_per_node_lps`).
PER_NODE_LPS = 31.5451

#: Burning junctions per severity tier, `fire.tier_overrides.<t>.max_affected_nodes`
#: in `data/scenario_configs/<net>_wildfire.yaml`. Severity scales the SIZE of
#: one fire, never the fire count.
TIER_CAPS = (1, 3, 5)


@pytest.fixture(scope="module")
def fig3():
    return pytest.importorskip("figures.fig3.make_fig3",
                               reason="figures extra not installed")


@pytest.fixture(scope="module")
def rows(fig3):
    """``{net: (ignition, {tier: Scenario}, wn, W, M, junctions)}``, computed once."""
    out = {}
    for net in NETWORKS:
        wn, W, M, junctions, _ = fig3.load_network(net)
        corpus = fig3.load_corpus(net, "eval")
        ignition, trio = fig3.select_row(corpus, M, junctions)
        out[net] = (ignition, trio, wn, W, M, junctions)
    return out


@pytest.mark.parametrize("net", NETWORKS)
def test_selection_matches_the_shipped_figure(rows, net) -> None:
    ignition, trio, *_ = rows[net]
    want_ign, want_ids = SHIPPED[net]
    assert ignition == want_ign
    assert {t: s.scenario_id for t, s in trio.items()} == want_ids


@pytest.mark.parametrize("net", NETWORKS)
def test_selection_is_deterministic(fig3, rows, net) -> None:
    """Re-running the rule on a freshly loaded corpus gives the same three cells."""
    ignition, trio, _wn, _W, M, junctions = rows[net]
    again_ign, again = fig3.select_row(fig3.load_corpus(net, "eval"), M, junctions)
    assert again_ign == ignition
    assert {t: s.scenario_id for t, s in again.items()} == \
           {t: s.scenario_id for t, s in trio.items()}


@pytest.mark.parametrize("net", NETWORKS)
def test_row_shares_one_ignition_hits_the_caps_and_nests(fig3, rows, net) -> None:
    ignition, trio, *_ = rows[net]
    assert {s.ignition for s in trio.values()} == {ignition}
    assert [len(trio[t].burning) for t in (1, 2, 3)] == list(TIER_CAPS)
    # the caps come off the records themselves, not a hard-coded table
    assert [trio[t].cap for t in (1, 2, 3)] == list(TIER_CAPS)
    for t in (1, 2):
        assert set(trio[t].burning) <= set(trio[t + 1].burning), (
            f"{net} tier {t} is not a subset of tier {t + 1}")


@pytest.mark.parametrize("net", NETWORKS)
def test_only_consumer_junctions_burn(fig3, rows, net) -> None:
    """Agrees with the canonical consumer rule — no flange, no split node."""
    from scripts.data.generate_scenarios import consumer_junctions

    _ign, trio, wn, _W, _M, junctions = rows[net]
    canonical = set(consumer_junctions(list(wn.junction_name_list)))
    assert set(junctions) == canonical
    for s in trio.values():
        assert set(s.burning) <= canonical
        assert s.ignition in canonical


@pytest.mark.parametrize("net", NETWORKS)
def test_front_rings_are_the_generators_law(fig3, rows, net) -> None:
    """The drawn ring radius is ``rate_m_per_step x elapsed``, and it bounds the
    nodes that have caught by that step exactly — the generator ignites a node at
    ``ceil(distance / rate_m_per_step)``."""
    _ign, trio, _wn, _W, M, _junctions = rows[net]
    for s in trio.values():
        rate = s.spread_rate_m_per_h / fig3.STEPS_PER_HOUR
        assert rate == pytest.approx(12.5)          # 150 m/h at a 5 min step
        o = M[s.ignition]
        for j in s.burning:
            d = float(np.hypot(*(M[j] - o)))
            offset = s.ignite_step[j] - s.start_step
            assert offset == (0 if d <= 0.0 else math.ceil(d / rate)), (
                f"{net} {s.scenario_id} {j}: step offset {offset} != "
                f"ceil({d:.3f} / {rate})")
            # the node is inside its own ring, by less than one step
            assert 0.0 <= rate * offset - d < rate + 1e-9


@pytest.mark.parametrize("net", NETWORKS)
def test_every_burning_node_is_inside_the_shared_window(fig3, rows, net) -> None:
    ignition, trio, _wn, W, M, _junctions = rows[net]
    half = fig3.row_half_side(trio, M, ignition)
    assert half >= fig3.WINDOW_MIN_HALF_M
    ext, mpu = fig3.window(W[ignition], half)
    for s in trio.values():
        for j in s.burning:
            x, y = W[j]
            assert ext[0] <= x <= ext[2] and ext[1] <= y <= ext[3], (
                f"{net} {s.scenario_id}: {j} falls outside the drawn window")


@pytest.mark.parametrize("net", NETWORKS)
def test_peak_request_is_the_sum_of_uniform_draws(rows, net) -> None:
    """Every burning junction draws the same 500 US gpm.

    The peak the scenario asks for is the sum over the junctions burning at
    that step, each contributing ``PER_NODE_LPS``.
    """
    import json as _json

    _ign, trio, *_ = rows[net]
    path = (REPO / 'data' / 'networks' / net / 'scenarios' / 'eval'
            / 'scenarios.jsonl')
    want = {s.scenario_id for s in trio.values()}
    seen = set()
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            r = _json.loads(line)
            if str(r['scenario_id']) not in want:
                continue
            seen.add(str(r['scenario_id']))
            burst = (r['fire']['bursts'] or [{}])[0]
            per_step = burst.get('per_step_requested_lps') or {}
            assert per_step, f'{net} {r["scenario_id"]} has no profile'
            peak_step = max(per_step, key=lambda k: sum(per_step[k].values()))
            byj = per_step[peak_step]
            for j, q in byj.items():
                assert abs(float(q) - PER_NODE_LPS) < 1e-3, (
                    f'{net} {j} draws {q} L/s, not {PER_NODE_LPS}')
            s = next(x for x in trio.values()
                     if x.scenario_id == str(r['scenario_id']))
            assert float(s.total_lps.max()) == pytest.approx(
                sum(byj.values()), rel=1e-6)
    assert seen == want


def test_only_the_shipped_combination_writes_fig3() -> None:
    """A diagnostic run must not overwrite ``figures/fig3/fig_corpus.{png,pdf}``."""
    src = (REPO / "figures" / "fig3" / "make_fig3.py").read_text(encoding="utf-8")
    assert '"" if args.scenario_set == "eval" else f"_{args.scenario_set}"' in src
    assert '"_independent" if args.independent else ""' in src
    assert '"_nobasemap" if args.no_basemap else ""' in src
