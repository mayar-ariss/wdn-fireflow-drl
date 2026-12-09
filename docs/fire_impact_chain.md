# Wildfire impact chain: the scenario model

Every scenario is one fire through four linked layers, each a published model or a stated assumption. It replaced
the circular front, whose generator and corpus were removed on 2026-12-07 (in git history before that).

```
python scripts/data/generate_scenarios.py --config data/networks/morganfield/scenario_config.yaml
```

That writes the shipped corpus, `data/networks/morganfield/scenarios/`, byte for byte in about 20 s. Code: `wds/fire/`
(`fuel_models.py`, `surface.py`, `chain.py`); the env side is `EpanetControlEnv._apply_impacts`. Every parameter is in
`fire.chain` of `data/networks/morganfield/scenario_config.yaml`, marked SOURCED or ASSUMPTION.

## Layers

| Layer | Model | Source |
|---|---|---|
| Hazard | Rothermel (1972) surface spread with Albini (1976) forms; Scott & Burgan (2005) fuel models and moisture scenarios; Anderson (1983) length-to-width ellipse, capped at 8. Point ignition, constant wind, flat ground: the BehavePlus SURFACE + SIZE assumptions. Growth stops after a sampled spread period. | Ported line by line from the USFS Behave library (public domain). |
| Exposure | Pipe polylines (INP vertices, 25 m samples) and pump stations. Demand is allocated by pipe length, so a junction's services lie along the nearer half of each pipe it ends (its catchment). Each service is placed on the catchment by length and exposed when the front reaches that spot. | Model geometry |
| Damage | Buried mains are not damaged. Each junction serves its share of the system's 2,221 connections by base demand. An exposed structure is lost with `structure_loss_prob`. Its open plumbing drains through the meter, `Q = 20 gpm sqrt(p / 15 psi)`, until crews isolate it, and it stops consuming domestic demand. A pump loses power from the front's first contact with the disk of radius `power_loss_buffer_m` around it (exact: at ignition if the disk holds it, else on a 720-point rim). | AWWA C700 meter rating; EPA SDWIS (PWSID KY1130293) connection count |
| Response | Engines draw the ISO needed fire flow (500 gpm for dwellings more than 100 ft apart) at junctions whose catchment burns, in arrival order, at most `n_engines` at once, drawn per scenario from `engines` (3 to 12). They arrive after an NFPA 1720 rural response time. A site whose structures burned out (front arrival + its `structure_burn_hours` draw) before an engine was free is skipped, so no engine starts more than 2 h after the front. | ISO NFF, NFPA 1720 |

Tier is the day's fire-danger class: tier 1 / 2 / 3 = moisture D3L3 / D2L2 / D1L1, with 20-ft wind 1-4 / 4-8 / 8-12 m/s.
The corpus is conditioned on the fire reaching a consumer junction early enough for an engine to start drawing
before the horizon. Other ignitions are resampled; `metadata.ignition_attempts` records how many draws that took.

## Scenario contract

`fire.mode: profile`: one burst carries the engines' `per_step_requested_lps`. The chain adds:

```
fire.impacts.leaks:  [{junction, start_step, end_step, coef_si, n_services_lost, n_services}]
fire.impacts.pumps:  [{pump, start_step, end_step, cause: "power"}]
fire.metadata.hazard: the ellipse (x0, y0, t0_s, t_stop_s, heading_deg, a, b, c, ...), fuel, moisture, wind
```

`coef_si` is in m³/s per m^0.5 of pressure head. On each step the env applies `fire.impacts` between the action and
the solve:

- Each leak is an EPANET emitter, converted to the model's native units.
- Domestic demand at a junction scales by `1 - lost / services` once each leak starts. Isolation stops the leak, not
  the loss.
- A pump without power is held off. `catalog.write_setting` keeps the agent's latest command for it and restores that
  command when power returns.
- Fire delivery subtracts the leak from `EN.DEMAND`.
- `info` gains `leak_total_lps` and `n_pumps_out`.

EPANET 2.2 stops updating a node's emitter flow once its coefficient is 0, but keeps reporting the last value in
`EN.DEMAND`. Hydraulics are unaffected; reporting is not. So an isolated leak is written as a negligible coefficient,
and resets restore emitters before `ENinitH`.

## Validation

- `surface.py` matches compiled Behave to 1e-9 relative on 3,300 cases (22 fuel models × 5 moisture sets × 5 winds ×
  2 wind heights × 3 wind/slope cases): head, backing and flanking rate, L/B, intensity, flame length, direction.
  `tests/test_fire_chain.py` checks 472 of them, from `scripts/validation/behave_reference/` (driver source included).
- Ellipse arrival times equal Behave's spread-from-ignition-point rate along every tested ray.
- Env: a leak draws exactly `C sqrt(p)`; the pump hold and restore work; a reused reset after a leak and an outage
  reproduces a fresh env, including `EN.DEMAND` at the leak node.

## The Morganfield train corpus (median [p10-p90])

| Tier (n) | Head ROS m/h | Flame m | Junctions reached | Fire sites | Services lost | Leak if all open, L/s at 40 m | Any pump out | Ignitions drawn |
|---|---|---|---|---|---|---|---|---|
| 1 (2509) | 38 [19-66] | 0.3 | 2 [1-5] | 2 [1-5] | 0 [0-2] | 0 [0-5] | 3 % | 12 |
| 2 (1776) | 678 [388-950] | 1.4 | 10 [1-91] | 7 [1-25] | 9 [0-64] | 22 [0-157] | 23 % | 2 |
| 3 (715) | 2559 [290-3226] | 2.6 | 33 [1-192] | 10 [1-29] | 21 [1-145] | 52 [2-356] | 39 % | 2 |

For scale, total base demand is 87.9 L/s (84.3 L/s at the 259 consumer junctions). 5 train scenarios are
volume-limited (`scenario_severity.json`). Do-nothing (`eval_baselines.py` on `h1_bar`) collapses on 99 of 300 eval
scenarios (tier 1 / 2 / 3: 14 / 54 / 62 %) and 34 of 50 stress scenarios.

## What drives collapse

- **Fire draw.** Engines, site hours, fire growth and fuel set how much hydrant flow the network must carry, and they
  move do-nothing collapse most (below).
- **Pump stations.** In the 200-fire base arm below, every scenario with a de-powered pump collapses under do-nothing,
  a median 9 steps (45 min) after the outage and at most 33. Power is therefore never restored in time, and
  `power_restore_hours` changes no outcome. Pumps P-151, P-290, P-346 and P-359 trip together: one station.
- **Leaks** are second order at the SDWIS service count: `structure_loss_prob` from 0.05 to 0.3 moves collapse by
  1.5 points.

## Sensitivity

One `fire.chain` key changed at a time, 200 training-distribution fires on the stress seeds, do-nothing on `h1_bar`.
Δ is the change in collapse against the base arm, paired by scenario, with a bootstrap 95 % interval. Arms that keep
the hazard draws keep the same fires, so their intervals are tight; fuel, wind, growth and ignition arms draw other
fires. Reproduce with `python scripts/validation/scenario_sensitivity.py --out runs/morganfield/sensitivity`
(about 15 min on 8 cores).

| Assumption (configured) | Arm | Collapse | Δ collapse [95 % CI] |
|---|---|---|---|
| base | | 32.0 % | |
| `fuel_models` (GR2 0.7, TL6 0.3) | all TL6 | 11.0 % | −21.0 [−27.5, −14.5] |
| | all GR2 | 36.5 % | +4.5 [+0.5, +8.5] |
| `spread_duration_hours` (2-8) | 1-4 | 22.5 % | −9.5 [−15.5, −3.5] |
| | 4-12 | 37.0 % | +5.0 [−1.0, +11.0] |
| `site_hours` (1-3) | 0.5-1.5 | 27.5 % | −4.5 [−7.5, −2.0] |
| | 2-6 | 36.0 % | +4.0 [+1.0, +7.0] |
| `engines` (3-12) | 3 | 28.0 % | −4.0 [−7.0, −1.0] |
| | 3-24 | 33.5 % | +1.5 [0.0, +3.5] |
| `ignition_buffer_m` (2000) | 1000 | 32.0 % | 0.0 [−6.5, +6.0] |
| | 4000 | 29.0 % | −3.0 [−9.5, +4.0] |
| `ignition_hours` (0-24) | 10-18 | 33.5 % | +1.5 [−2.0, +5.0] |
| tier winds (1-4 / 4-8 / 8-12 m/s) | × 0.75 | 30.5 % | −1.5 [−6.0, +3.0] |
| | × 1.25 | 32.5 % | +0.5 [−4.5, +5.0] |
| `structure_loss_prob` (0.1) | 0.05 | 30.5 % | −1.5 [−3.5, 0.0] |
| | 0.2 / 0.3 | 33.5 % | +1.5 [0.0, +3.5] |
| `structure_burn_hours` (0.5-2) | 0.25-1 / 1-4 | 32.0 / 33.0 % | 0.0 / +1.0 |
| `isolation_delay_hours` (2-8) | 0.5-2 / 8-16 | 31.0 / 32.0 % | −1.0 / 0.0 |
| `power_loss_buffer_m` (100) | 50 / 300 | 32.0 / 32.5 % | 0.0 / +0.5 |
| `power_restore_hours` (4-24) | 2-8 / 12-48 | 32.0 / 32.0 % | 0.0 / 0.0 (identical episodes) |

The fuel mix is the assumption that matters: it is the hazard limitation below, and LANDFIRE fuels replace it.

**Pressure threshold.** The env's pressure-driven analysis curtails every demand below 25 m, fire draw included,
because EPANET 2.2 has one threshold; a hydrant would keep flowing down to 14 m residual. With 14 m for every demand,
do-nothing on eval collapses on 105 of 300 instead of 99 (6 more, none fewer), and the delivered share of the fire
request while a fire is active rises from 0.943 to 0.956 (episodes below 0.9: 20 % → 13 %). The true split (25 m
domestic, 14 m fire) lies between the two runs, so the single threshold understates fire draw by at most that much.

## Limitations, largest first

1. **One fuel, flat ground, constant wind.** Morganfield's box is 27 % burnable (`fire_spread_model.md` §6), yet the
   chain burns every fuel as GR2 or TL6, town included, so tier 2-3 reach is an upper bound. The fuel mix alone moves
   do-nothing collapse from 11 to 37 % (Sensitivity). The fix is that document's plan: arrival times from an engine on
   LANDFIRE FBFM40. Only `EllipseFire.arrival_s` needs replacing; exposure, damage and response read nothing else.
2. **Pump power** is a buffer around the station; the feeder topology, backup generators and utility shutoffs are not
   modelled. A de-powered station collapses the network under do-nothing within 3 h, so this layer matters more than
   its parameters suggest.
3. **One PDA threshold** (25 m) for domestic and fire demand: bounded above (Sensitivity).
4. **`structure_loss_prob` (0.1) is unsourced**, but at the SDWIS service count it moves collapse by 1.5 points.
5. Not modelled: crown fire, spotting, structure-to-structure spread, evacuation demand, contamination, burned
   above-ground pipe, mutual aid beyond the `engines` range, and engine dispatch other than arrival order.
