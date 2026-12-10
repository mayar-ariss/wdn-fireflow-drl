# Wildfire impact chain: the scenario model

Every scenario is one fire through four linked layers, each a published model or a stated assumption. It replaced
the circular front, whose generator and corpus were removed on 2026-12-07 (in git history before that).

```
python scripts/data/generate_scenarios.py --config data/networks/morganfield/scenario_config.yaml
```

That writes the corpus, `data/networks/morganfield/scenarios/`, byte for byte, at about 4.5 s of CPU per scenario
(eval and stress in 7 min on 8 cores, train in about 50 min). **The shipped corpus is still the single-fuel ellipse's**
(generated before 2026-12-09, when the landscape replaced it): regenerate it, then every file stamped with its hash.
Code: `wds/fire/` (`fuel_models.py`, `surface.py`, `landscape.py`, `chain.py`); the env side is
`EpanetControlEnv._apply_impacts`. Every parameter is in `fire.chain` of `data/networks/morganfield/scenario_config.yaml`,
marked SOURCED or ASSUMPTION. The landscape is `data/networks/morganfield/landscape/`, written by
`scripts/data/fetch_landscape.py`.

To browse a corpus, run `python figures/fire_dashboard/make_dashboard.py --scenarios <corpus>` and open
`runs/fire_dashboard/index.html`: every fire's burn scar on the fuel map, how often each pixel burns, one fire replayed
over the day, and the distributions by tier.

## Layers

| Layer | Model | Source |
|---|---|---|
| Hazard | Minimum travel time (Finney 2002, FlamMap and FSim's algorithm) on 40 m pixels (`cell_m`). At 10 m, WorldCover's land cover says what covers the ground (trees, grass, crops, built-up, water, bare); LANDFIRE says which Scott & Burgan (2005) model it burns as, that of the nearest 30 m cell of the same family; footprints are roofs. A 40 m pixel burns as the most common of its sixteen, with LANDFIRE's slope and aspect. Vegetation spreads at its Rothermel (1972) rate with Albini (1976) forms and Anderson (1983) shape. Every building is a node joined to the pixels its footprint touches or borders. A building catches when the front reaches one of them, with `structure_loss_prob` drawn per building and fire. A burning building lights those pixels, and every building within `max_gap_m`, in Hamada's (1951) time from one building to the next, with the HAZUS low-wind correction, as ELMFIRE implements it. Cropland burns as its field's crop leaves it in the fire seasons, by USDA's Cropland Data Layer (`crop_fuels`: corn GR2, soybeans GR1, winter wheat green and unburnable), other cropland as `cropland_as` (GR2); water, roads and other built-up and bare pixels stop the front. Point ignition. The wind changes every hour, following a real fire-season record at Evansville from the ignition's hour of day (`wind`); the front grows under each hour's wind from where the last left it, as FSim restarts from each day's perimeter, carrying each part-crossed step into the next hour at its new rate. Growth stops after a sampled period. | Behave ported line by line from the USFS library (public domain); ESA WorldCover 2021 (CC BY 4.0); LANDFIRE LF2025/LF2020; USDA NASS Cropland Data Layer 2025 (public domain); ASOS EVV hourly wind, 2005-2025, via the Iowa Environmental Mesonet; Microsoft Global ML Building Footprints (ODbL); Hamada re-implemented from ELMFIRE's published equations |
| Exposure | Pipe polylines (INP vertices, 25 m samples) and pump stations. Demand is allocated by pipe length, so a junction's services lie along the nearer half of each pipe it ends (its catchment). Each service is placed on the catchment by length; its structure is the building with the nearest centroid within `exposure_m` (30 m, the home ignition zone) of that spot. | Model geometry; Cohen (2000) |
| Damage | Buried mains are not damaged. Each junction serves its share of the system's 2,221 connections by base demand. A service is lost when its building burns, unless fire-resistant (`fire_resistant`, 0). A service with no building that near is lost with `structure_loss_prob` when the front first burns a pixel within `exposure_m` of it. A lost structure's open plumbing drains through the meter, `Q = 20 gpm sqrt(p / 15 psi)`, until crews isolate it, and it stops consuming domestic demand. A pump loses power when the front first burns a pixel within `power_loss_buffer_m` of it. | AWWA C700 meter rating; EPA SDWIS (PWSID KY1130293) connection count |
| Response | Engines draw the ISO needed fire flow (500 gpm for dwellings more than 100 ft apart) at junctions whose catchment burns, in arrival order, at most `n_engines` at once, drawn per scenario from `engines` (3 to 12). They arrive after an NFPA 1720 rural response time. A site whose structures burned out (front arrival + its `structure_burn_hours` draw) before an engine was free is skipped, so no engine starts more than 2 h after the front. | ISO NFF, NFPA 1720 |

Tier is the day's fire-danger class: tier 1 / 2 / 3 = moisture D3L3 / D2L2 / D1L1, with 20-ft wind 1-4 / 4-8 / 8-12 m/s
at ignition. The hours after follow a real record: among the EVV reports in Kentucky's fire seasons (KRS 149.400) at
the ignition's hour of day, one of the 50 whose speed is closest to the tier's draw, its direction as reported and its
speeds scaled to the draw.
The corpus is conditioned, as under the ellipse, on the fire reaching a consumer junction early enough for an engine
to start drawing before the horizon. After the weather, one reverse minimum-travel-time run from every consumer
junction, each step at its fastest hour's rate, gives every pixel from which a fire might reach the network in time;
a pixel that cannot burn never does. The ignition is drawn uniformly over those pixels of the ignition box (the
consumer box grown by `ignition_buffer_m`), town included, and kept if its forward run does reach the network in
time, else drawn again (`metadata.ignition_draws`). The bound is exact under a steady wind, so the draw then always
holds. That is the ellipse's uniform ignition in the box conditioned on reaching the network. The weather is redrawn
only if no pixel qualifies; `metadata.ignition_attempts` records how many draws that took.

## Scenario contract

`fire.mode: profile`: one burst carries the engines' `per_step_requested_lps`. The chain adds:

```
fire.impacts.leaks:  [{junction, start_step, end_step, coef_si, n_services_lost, n_services}]
fire.impacts.pumps:  [{pump, start_step, end_step, cause: "power"}]
fire.metadata.hazard: x0, y0, t0_s, t_stop_s, heading_deg and wind_20ft_m_s (one per hour from ignition),
                      wind_record (the EVV hour the wind starts from), moisture_scenario, ignition_fuel,
                      catch_seed (which buildings catch), burned_ha, buildings_burned (replay_fire replays it)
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
- `tests/test_fire_landscape.py`: on uniform fuel the landscape arrival is within 5 % (L/B 1.6) and 7 % (L/B 2.5) of
  Behave's ellipse, with under 1 % mean bias. A windless fire runs up- and downslope at Behave's head and backing
  rates. A one-pixel firebreak holds. Square houses 10 m apart pass fire downwind and upwind at exactly Hamada's
  rates, and not at all past `max_gap_m`. A building bridges a firebreak only if it catches. Hamada is round in
  calm. The reverse field from a set of points equals the forward arrival from every pixel, buildings included.
  A steady wind cut into 120 two-minute periods spreads exactly as one (steps part-crossed at many boundaries); a wind
  turning from north to east bends the scar north-east, and the reverse field stays a lower bound on every arrival.
- `tests/test_fire_chain.py`: the wind follows a record from the ignition's hour, scaled to the tier's draw, holding
  the last direction through a calm hour and skipping stretches with a missing report.
- Env: a leak draws exactly `C sqrt(p)`; the pump hold and restore work; a reused reset after a leak and an outage
  reproduces a fresh env, including `EN.DEMAND` at the leak node.

## The Morganfield corpus (median [p10-p90])

Landscape hazard, eval and stress splits generated from the current config (not shipped yet):

| Split, tier (n) | Burned ha | Buildings burned | Junctions reached | Fire sites | Services lost | Leak if all open, L/s at 40 m | Any pump out |
|---|---|---|---|---|---|---|---|
| eval 1 (166) | 1.9 [0.16-13] | 0 [0-26] | 2 [1-7] | 2 [1-7] | 0 [0-9] | 0 [0-22] | 5 % |
| eval 2 (87) | 172 [18-626] | 18 [0.6-150] | 6 [1-33] | 5 [1-17] | 6 [0-61] | 15 [0-150] | 13 % |
| eval 3 (47) | 1,392 [225-4,094] | 90 [5.6-398] | 10 [1-77] | 7 [1-26] | 6 [0-144] | 15 [0-353] | 19 % |
| stress 3 (50) | 5,416 [850-11,328] | 498 [24-1,471] | 34 [1-175] | 14 [1-47] | 29 [0-439] | 71 [0-1,079] | 40 % |

Do-nothing (`eval_baselines.py` on `h1_bar`) collapses on 69 of these 300 eval scenarios (tier 1 / 2 / 3: 8 / 39 /
47 %) and 27 of 50 stress scenarios, against 99 (14 / 54 / 62 %) and 34 on the ellipse corpus. Ignitions spread as
the ellipse's do: median 208 m from the nearest junction (ellipse 181 m), 90th percentile 1.8 km (2.1 km); 26 % lie
in LANDFIRE's NB1 town. Fires collapse the network less often than under the ellipse because they burn the real
ground: soybean fields slow them, wheat, roads, water and town without fuel stop them, a building catches from the
front one time in ten, and the wind turns. Some stress fires reach the landscape's edge (box + 2 km), so their
burned area is a lower bound. Eval and stress generate in 15 min on 6 workers.

The shipped train corpus, single-fuel ellipse (for comparison until it is regenerated):

| Tier (n) | Head ROS m/h | Flame m | Junctions reached | Fire sites | Services lost | Leak if all open, L/s at 40 m | Any pump out | Ignitions drawn |
|---|---|---|---|---|---|---|---|---|
| 1 (2509) | 38 [19-66] | 0.3 | 2 [1-5] | 2 [1-5] | 0 [0-2] | 0 [0-5] | 3 % | 12 |
| 2 (1776) | 678 [388-950] | 1.4 | 10 [1-91] | 7 [1-25] | 9 [0-64] | 22 [0-157] | 23 % | 2 |
| 3 (715) | 2559 [290-3226] | 2.6 | 33 [1-192] | 10 [1-29] | 21 [1-145] | 52 [2-356] | 39 % | 2 |

For scale, total base demand is 87.9 L/s (84.3 L/s at the 259 consumer junctions). 5 train scenarios are
volume-limited (`scenario_severity.json`). On the ellipse corpus do-nothing collapsed on 99 of 300 eval scenarios
(tier 1 / 2 / 3: 14 / 54 / 62 %) and 34 of 50 stress scenarios. The rest of this section and Sensitivity were measured
on the ellipse corpus.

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
fires.

**Landscape hazard** (2026-12-09, 40 m pixels, crop fields, hourly wind; `--arms
crop_none,crops_uniform,gap_15,gap_50,resistant_0.3 --jobs 1`, about 45 min on 8 cores). The ignition is drawn among
the pixels whose fire reaches the network, and kept by a forward run, so an arm that changes the spread draws other
fires as well as other outcomes; the intervals are wide for that reason.

| Assumption (configured) | Arm | Collapse | Δ collapse [95 % CI] |
|---|---|---|---|
| base | | 19.5 % | |
| `cropland_as`, `crop_fuels` (by crop) | all unburnable | 29.0 % | +9.5 [+2.0, +17.0] |
| `crop_fuels` (corn GR2, soybeans GR1, wheat none) | all GR2 | 20.5 % | +1.0 [−5.0, +7.0] |
| `max_gap_m` (30) | 15 | 21.5 % | +2.0 [−2.5, +6.5] |
| | 50 | 22.5 % | +3.0 [−2.0, +8.0] |
| `fire_resistant` (0) | 0.3 | 22.0 % | +2.5 [−1.5, +7.0] |

Unburnable cropland keeps fires in and around town, where they burn buildings and open services. Whether the fields
burn by crop or all alike changes the scars' shape but not collapse measurably, and nor does any town assumption.

**Ellipse hazard** (before 2026-12-09; its `fuel_models` arms no longer exist). Reproduce with
`python scripts/validation/scenario_sensitivity.py --out runs/morganfield/sensitivity` (about 15 min on 8 cores).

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

Under the ellipse the fuel mix was the assumption that mattered; LANDFIRE fuels replaced it.

**Pressure threshold.** The env's pressure-driven analysis curtails every demand below 25 m, fire draw included,
because EPANET 2.2 has one threshold; a hydrant would keep flowing down to 14 m residual. With 14 m for every demand,
do-nothing on eval collapses on 105 of 300 instead of 99 (6 more, none fewer), and the delivered share of the fire
request while a fire is active rises from 0.943 to 0.956 (episodes below 0.9: 20 % → 13 %). The true split (25 m
domestic, 14 m fire) lies between the two runs, so the single threshold understates fire draw by at most that much.

## Limitations, largest first

1. **Cropland burns as its crop's residue.** It is 67 % of the landscape, and LANDFIRE and FSim leave it
   unburnable. Each field burns as the CDL's 2025 crop leaves it (corn GR2, soybeans GR1, winter wheat green); the
   mapping is an assumption, fields rotate from year to year, and tillage, grazing and harvest dates are not known.
   Burning it
   carries fires across the countryside to the network, as under the ellipse. Without it, fires stay near town: 8 %
   of ignitions lie more than 1 km from a junction and 42 % in town, against 26 % and 22 % (200 fires each), and
   collapse rises 9.5 points (Sensitivity). Green
   crops in the growing season would not burn.
2. **Town spread is unsourced for this town and unsuppressed.** Hamada was fitted to Japanese cities, applied here
   to each pair of buildings; `max_gap_m`, `fire_resistant` and `structure_loss_prob`, now the chance a building
   catches from the front, are assumptions. Yards burn as the nearest LANDFIRE grass (mostly GR2), not as mown lawn.
   Engines draw water but never slow the front. Wind from one station 50 km away, hourly (no gusts or terrain
   steering within the hour); moisture fixed for the day; surface fire, no spotting:
   embers, how most real fires enter towns, are not modelled.
3. **Pump power** is a buffer around the station; the feeder topology, backup generators and utility shutoffs are not
   modelled. A de-powered station collapses the network under do-nothing within 3 h, so this layer matters more than
   its parameters suggest.
4. **One PDA threshold** (25 m) for domestic and fire demand: bounded above (Sensitivity).
5. **`structure_loss_prob` (0.1) is unsourced.** It is the chance a building catches from the front at its wall,
   and the loss chance of a service with no building within 30 m; under the ellipse it moved collapse by 1.5 points.
   Diagonal steps pass between two non-burnable pixels that touch only at a corner, so a road drawn as a staircase
   can leak fire. At 40 m, a road, stream or tree line narrower than about 20 m is outvoted by what lies around it
   and vanishes; `cell_m: 10` keeps them, at about ten times the cost.
6. Not modelled: crown fire, suppression of the front, evacuation demand, contamination, burned above-ground pipe,
   mutual aid beyond the `engines` range, and engine dispatch other than arrival order.
