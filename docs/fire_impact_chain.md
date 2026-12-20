# Wildfire impact chain: the scenario model

Every scenario is one fire through four linked layers, each a published model or a stated assumption. It replaced
the circular front, whose generator and corpus were removed on 2026-12-07 (in git history before that).

```
python scripts/data/generate_scenarios.py --config data/networks/<net>/scenario_config.yaml
```

That writes the corpus, `data/networks/<net>/scenarios/`. A new corpus makes every file stamped with the old
corpus's hash (labels, bars) stale.
Code: `wds/fire/` (`fuel_models.py`, `surface.py`, `landscape.py`, `chain.py`); the env side is
`EpanetControlEnv._apply_impacts`. Every parameter is in `fire.chain` of `data/networks/<net>/scenario_config.yaml`,
marked SOURCED or ASSUMPTION. The landscape is `data/networks/<net>/landscape/`, written by
`scripts/data/fetch_landscape.py`.

To browse a corpus, run `python figures/fire_dashboard/make_dashboard.py --config data/networks/<net>/scenario_config.yaml` and open
`runs/fire_dashboard/index.html`: every fire's burn scar on the fuel map, how often each pixel burns, one fire replayed
over the day, and the distributions by tier.

## Layers

| Layer | Model | Source |
|---|---|---|
| Hazard | Minimum travel time (Finney 2002, FlamMap and FSim's algorithm) on 40 m pixels (`cell_m`). At 10 m, WorldCover's land cover says what covers the ground (trees, grass, crops, built-up, water, bare); LANDFIRE says which Scott & Burgan (2005) model it burns as, that of the nearest 30 m cell of the same family; footprints are roofs. A 40 m pixel burns as the most common of its sixteen, with LANDFIRE's slope and aspect. Vegetation spreads at its Rothermel (1972) rate with Albini (1976) forms and Anderson (1983) shape. Every building is a node joined to the pixels its footprint touches or borders. A building catches when the front reaches one of them, with `structure_loss_prob` drawn per building and fire. A burning building lights those pixels, and every building within `max_gap_m`, in Hamada's (1951) time from one building to the next, with the HAZUS low-wind correction, as ELMFIRE implements it. Cropland burns as its field's crop leaves it in the fire seasons, by USDA's Cropland Data Layer (`crop_fuels`: corn GR2, soybeans GR1, winter wheat green and unburnable), other cropland as `cropland_as` (GR2); water, roads and other built-up and bare pixels stop the front. Point ignition. The wind changes every hour, following a real fire-season record at an ASOS station from the ignition's hour of day (`wind`); the front grows under each hour's wind from where the last left it, as FSim restarts from each day's perimeter, carrying each part-crossed step into the next hour at its new rate. Growth stops after a sampled period. | Behave ported line by line from the USFS library (public domain); ESA WorldCover 2021 (CC BY 4.0); LANDFIRE LF2025/LF2020; USDA NASS Cropland Data Layer 2025 (public domain); ASOS hourly wind via the Iowa Environmental Mesonet; Microsoft Global ML Building Footprints (ODbL); Hamada re-implemented from ELMFIRE's published equations |
| Exposure | Pipe polylines (INP vertices, 25 m samples) and pump stations. Demand is allocated by pipe length, so a junction's services lie along the nearer half of each pipe it ends (its catchment). Each service is placed on the catchment by length; its structure is the building with the nearest centroid within `exposure_m` (30 m, the home ignition zone) of that spot. | Model geometry; Cohen (2000) |
| Damage | Buried mains are not damaged. Each junction serves its share of the system's service connections (`service_connections`) by base demand. A service is lost when its building burns, unless fire-resistant (`fire_resistant`, 0). A service with no building that near is lost with `structure_loss_prob` when the front first burns a pixel within `exposure_m` of it. A lost structure's open plumbing drains through the meter, `Q = 20 gpm sqrt(p / 15 psi)`, until crews isolate it, and it stops consuming domestic demand. A pump loses power when the front first burns a pixel within `power_loss_buffer_m` of it. | AWWA C700 meter rating; EPA SDWIS connection count |
| Response | Engines draw the ISO needed fire flow (500 gpm for dwellings more than 100 ft apart) at junctions whose catchment burns, in arrival order, at most `n_engines` at once, drawn per scenario from `engines` (3 to 12). They arrive after an NFPA 1720 rural response time. A site whose structures burned out (front arrival + its `structure_burn_hours` draw) before an engine was free is skipped, so no engine starts more than 2 h after the front. | ISO NFF, NFPA 1720 |

Tier is the day's fire-danger class: tier 1 / 2 / 3 = moisture D3L3 / D2L2 / D1L1, with 20-ft wind 1-4 / 4-8 / 8-12 m/s
at ignition. The hours after follow a real record: among the station's reports in Kentucky's fire seasons (KRS 149.400) at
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
                      wind_record (the station hour the wind starts from), moisture_scenario, ignition_fuel,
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

## Sensitivity

`python scripts/validation/scenario_sensitivity.py --network <net> --out runs/<net>/sensitivity` changes one
`fire.chain` key at a time on 200 training-distribution fires on the stress seeds, do-nothing on `h1_bar`.
Δ is the change in collapse against the base arm, paired by scenario, with a bootstrap 95 % interval. Arms that keep
the hazard draws keep the same fires, so their intervals are tight; fuel, wind, growth and ignition arms draw other
fires.

**Pressure threshold.** The env's pressure-driven analysis curtails every demand below 25 m, fire draw included,
because EPANET 2.2 has one threshold; a hydrant would keep flowing down to 14 m residual. The true split (25 m
domestic, 14 m fire) lies between a run at 25 m and one with 14 m for every demand.

## Limitations, largest first

1. **Cropland burns as its crop's residue.** LANDFIRE and FSim leave it unburnable. Each field burns as the CDL's
   2025 crop leaves it (corn GR2, soybeans GR1, winter wheat green); the mapping is an assumption, fields rotate from
   year to year, and tillage, grazing and harvest dates are not known. Burning it carries fires across the
   countryside to the network, as under the ellipse. Green crops in the growing season would not burn.
2. **Town spread is unsourced and unsuppressed.** Hamada was fitted to Japanese cities, applied here
   to each pair of buildings; `max_gap_m`, `fire_resistant` and `structure_loss_prob`, now the chance a building
   catches from the front, are assumptions. Yards burn as the nearest LANDFIRE grass, not as mown lawn.
   Engines draw water but never slow the front. Wind from one station, hourly (no gusts or terrain
   steering within the hour); moisture fixed for the day; surface fire, no spotting:
   embers, how most real fires enter towns, are not modelled.
3. **Pump power** is a buffer around the station; the feeder topology, backup generators and utility shutoffs are not
   modelled.
4. **One PDA threshold** (25 m) for domestic and fire demand: bounded above (Sensitivity).
5. **`structure_loss_prob` (0.1) is unsourced.** It is the chance a building catches from the front at its wall,
   and the loss chance of a service with no building within 30 m.
   Diagonal steps pass between two non-burnable pixels that touch only at a corner, so a road drawn as a staircase
   can leak fire. At 40 m, a road, stream or tree line narrower than about 20 m is outvoted by what lies around it
   and vanishes; `cell_m: 10` keeps them, at about ten times the cost.
6. Not modelled: crown fire, suppression of the front, evacuation demand, contamination, burned above-ground pipe,
   mutual aid beyond the `engines` range, and engine dispatch other than arrival order.
