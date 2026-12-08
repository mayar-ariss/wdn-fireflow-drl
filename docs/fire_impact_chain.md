# Wildfire impact chain: the scenario model

Every scenario is one fire through four linked layers, each a published model or a stated assumption. It replaced
the circular front, whose generator and corpus were removed on 2026-12-07 (in git history before that).

```
python scripts/data/generate_scenarios.py --config data/networks/morganfield/scenario_config.yaml
```

That writes the shipped corpus, `data/networks/morganfield/scenarios/`, byte for byte in about 20 s. Code: `wds/fire/`
(`fuel_models.py`, `surface.py`, `chain.py`); the env side is `EpanetControlEnv._apply_impacts`. Every parameter is in
`fire.chain` of the template `data/scenario_configs/wildfire_generic.yaml`, marked SOURCED or ASSUMPTION.

## Layers

| Layer | Model | Source |
|---|---|---|
| Hazard | Rothermel (1972) surface spread with Albini (1976) forms; Scott & Burgan (2005) fuel models and moisture scenarios; Anderson (1983) length-to-width ellipse, capped at 8. Point ignition, constant wind, flat ground: the BehavePlus SURFACE + SIZE assumptions. Growth stops after a sampled spread period. | Ported line by line from the USFS Behave library (public domain). |
| Exposure | Pipe polylines (INP vertices, 25 m samples) and pump stations. Demand is allocated by pipe length, so a junction's services lie along the nearer half of each pipe it ends (its catchment). Each service is placed on the catchment by length and exposed when the front reaches that spot. | Model geometry |
| Damage | Buried mains are not damaged. An exposed structure is lost with `structure_loss_prob`. Its open plumbing drains through the meter, `Q = 20 gpm sqrt(p / 15 psi)`, until crews isolate it, and it stops consuming domestic demand. A pump loses power while the front is within `power_loss_buffer_m`. | AWWA C700 meter rating; USGS per-capita use for services per junction |
| Response | Engines draw the ISO needed fire flow (500 gpm for dwellings more than 100 ft apart) at junctions whose catchment burns, in arrival order, at most `engines` at once. They arrive after an NFPA 1720 rural response time. | ISO NFF, NFPA 1720 |

Tier is the day's fire-danger class: tier 1 / 2 / 3 = moisture D3L3 / D2L2 / D1L1, with 20-ft wind 1-4 / 4-8 / 8-12 m/s.
The corpus is conditioned on the fire reaching a consumer junction early enough for an engine to start drawing
before the horizon. Other ignitions are resampled; `metadata.ignition_attempts` records how many draws that took.

## Scenario contract

The chain keeps `fire.mode: bursts`: one burst carries the engines' `per_step_requested_lps`. It adds:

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

`chain.impact_tensors(fire, geometry, T, dt)` rebuilds the spatio-temporal data from a stored scenario:

- `node` [T, N, 5]: burned fraction of the catchment, Byram intensity, fire flow, leak coefficient, demand scale;
- `edge` [T, E, 2]: burned length fraction, any burned;
- `pump_out` [T, P].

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
| 1 (2509) | 38 [19-66] | 0.3 | 2 [1-5] | 2 [1-5] | 3 [0-10] | 7 [0-25] | 3 % | 10 |
| 2 (1776) | 675 [128-947] | 1.4 | 11 [1-95] | 11 [1-29] | 44 [4-298] | 108 [11-731] | 24 % | 2 |
| 3 (715) | 2559 [287-3226] | 2.6 | 38 [1-197] | 19 [1-32] | 125 [13-688] | 307 [32-1691] | 40 % | 1 |

For scale, total base demand is 87.9 L/s. No scenario is volume-limited (`scenario_severity.json`). Under do-nothing
on `h1_prv_hinge`, 44 of the first 120 eval scenarios die, against 31 on the removed circular corpus. Leaks and
outages lower fire service against the same fires without impacts, for example 0.41 vs 0.94 served with four pumps
out.

## Limitations, largest first

1. **One fuel, flat ground, constant wind.** Morganfield's box is 27 % burnable (`fire_spread_model.md` §6), yet the
   chain burns every fuel as GR2 or TL6, town included, so tier 2-3 reach is an upper bound. The fix is that document's
   plan: arrival times from an engine on LANDFIRE FBFM40. Only `EllipseFire.arrival_s` / `intensity_kw_m` need
   replacing; exposure, damage and response read nothing else.
2. **`structure_loss_prob` (0.1) is unsourced** and scales leakage linearly. Sweep it.
3. **Services per junction** come from base demand at 0.009 L/s per household, about 9,800 services on Morganfield.
   Set `household_demand_lps` so the total matches the system's SDWIS connection count.
4. **Pump power** is a buffer around the station; the feeder topology, backup generators and utility shutoffs are not
   modelled.
5. Not modelled: crown fire, spotting, structure-to-structure spread, evacuation demand, contamination, burned
   above-ground pipe, and mutual aid beyond `engines`.
