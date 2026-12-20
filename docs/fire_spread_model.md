# Fire-spread model: the landscape-engine plan

> **Status, 2026-12-08.** The generator is the impact chain (`docs/fire_impact_chain.md`): Behave Rothermel spread
> with one fuel model per fire, flat ground and constant wind, plus exposure, damage and response layers. This
> document is the plan for its next hazard: an engine on LANDFIRE fuels whose arrival times replace
> `EllipseFire.arrival_s`, the only hazard output the other layers read.
>
> **2026-12-09.** Stage 0 is done, and an in-repo minimum-travel-time hazard on those fuels exists but is not wired into
> the generator (§9). No engine from §2 is built.
>
> **2026-12-09, later.** That hazard is now the generator's, with Hamada spread through town on Microsoft building
> footprints, cropland burning as cured GR2, and ignitions drawn over everything that reaches the network (§10).
> `EllipseFire` is removed.
>
> **2026-12-09, later still.** Fuel is made at 10 m (WorldCover land cover burning as LANDFIRE fuel models) and the
> fire runs on 40 m pixels of it with LANDFIRE terrain; every building footprint is a node, spreading building to
> building by Hamada pair by pair (§11). §10's district means are gone.
>
> **2026-12-09, latest.** Scars were still ellipses across farmland. Each field now burns as its crop leaves it (USDA
> Cropland Data Layer), and the wind changes every hour, following a real fire-season record (§12).

Paths without a root are in this repo; `mAIn/` and `netmatch/` are the author's sibling repositories `mAIn` and
`salhab_netmatch`. "Proposed" marks a design choice made here rather than taken from a source.

## Short answer

- **Model:** Rothermel surface spread in its Andrews 2018 form, on LANDFIRE FBFM40 fuels (Scott & Burgan's 40), with an elliptical fire shape. BehavePlus, FlamMap, FARSITE, FSim and WFDSS all use this physics, and every engine shortlisted here implements it ([INT-115](https://research.fs.usda.gov/treesearch/32533), [Andrews](https://research.fs.usda.gov/treesearch/55928), [S&B](https://research.fs.usda.gov/treesearch/9521), [TA1302](https://www.weather.gov/media/wrh/online_publications/TAs/TA1302.pdf), [FSim](https://research.fs.usda.gov/treesearch/39312)).
- **Implementation:** no candidate installs in the training env. The engine runs offline in its own env, and `generate_scenarios.py` only reads the arrival tables it writes. Stage 1 is a bake-off between two engines:
  - **pyretechnics** (preferred): documents time-varying weather, crown fire and seeded spotting.
  - **ForeFire**: GPL-3.0, wheels, the only published speed, operational in France.

  The first to pass the four §3 gates wins. If both pass, pyretechnics wins, provided you accept its non-commercial licence.
- **Fallback:** mAIn's minimum-travel-time (MTT) solver with Rothermel rates and constant weather. **ELMFIRE** is the building-spread cross-check.
- **Sampling:** target-first. Pick the hydrant first, then ignitions that reach it. (Done in-repo, §10, as one reverse run from every junction at once: a single target concentrates ignitions next to it.)

## 1. Why a landscape engine

The chain burns one fuel model per fire on flat ground under constant wind (`EllipseFire` in `wds/fire/chain.py`). It
burns town and cropland alike. An engine on LANDFIRE FBFM40 with terrain and hourly weather fixes the hazard without
touching exposure, damage or response.

## 2. Engines, all as out-of-process precomputes

**Why out of process.**
- **Training env** (`requirements-lock.txt`): Python 3.13, numpy 2.5.5, scipy 1.18.1, rasterio 1.5.2.
- **pyretechnics 2026.11.20** is an sdist-only Cython build pinning numpy~=1.26.2, scipy~=1.12.0, rasterio~=1.4.3 and Cython~=3.0.11 ([PyPI](https://pypi.org/pypi/pyretechnics/2026.11.20/json)). Its `~=3.11` pin admits Python 3.13, but numpy 1.26.4 and scipy 1.12.0 lack cp313 wheels ([numpy](https://pypi.org/pypi/numpy/1.26.4/json), [scipy](https://pypi.org/pypi/scipy/1.12.0/json)). Installing it would downgrade JAX's numpy. The supported route is Guix on Linux ([README](https://github.com/pyregence/pyretechnics)).
- **mAIn's MTT** needs rasterio, shapely and affine (`Grid.rasterize` in `mAIn/preprocess/firespread.py`) and contourpy (`perimeter_length`). These resolve in the training env too, but one contract for all engines keeps their pins out of the generator.

**Contract (proposed).**
1. `generate_scenarios.py` writes a request manifest: scenario id, child seed, target hydrant, first-threat step.
2. The precompute returns arrival times at every catchment point and pump-buffer rim point (what `EllipseFire.arrival_s` returns now) plus the ignition lon/lat, keyed by a hash of engine version, raster sha256s, weather, ignition cell, seed and parameters.
3. A second generator pass reads them, raises on a missing key, and runs the chain's exposure, damage and response on them unchanged.
4. The key enters `fire.metadata` and hence `scenario_hash` (`ScenarioSpec.hash` in `wds/scenarios/scenario_spec.py`; `_normalize_value` rounds floats to 8 decimals), and the engine's version enters `corpus.json`.

| | pyretechnics | ForeFire | ELMFIRE | mAIn MTT |
|---|---|---|---|---|
| Physics | Rothermel/Andrews, S&B, crown, Sardoy spotting ([docs](https://pyregence.github.io/pyretechnics)) | Rothermel/Andrews, S&B ([JOSS 2025](https://doi.org/10.21105/joss.08680)); no WUI layer found; spotting not documented | level set, Rothermel or FBP, spotting, suppression, structure spread + Hamada ([elmfire.io](https://elmfire.io)) | static Dijkstra (`firespread.solve`) |
| Weather in time | `SpaceTimeCube` | not verified | weather streams | constant ([FlamMap](https://owfflammaphelp62.firenet.gov/Tech_Topics/Tech_MTT.htm)) |
| Seed, output | `spot_config["random_seed"]`, `time_of_arrival` | not verified | not verified | `SeedSequence` (`06b_fire.main`), tested (`TestRotationAndSeed`) |
| Install | Py 3.12 + C toolchain, or Guix (WSL) | Python bindings; Linux/macOS wheels → WSL ([repo](https://github.com/forefireAPI/forefire)) | Fortran + MPI (WSL); file I/O per run | own venv |
| Speed | none published | >100 ha/s on one CPU (JOSS claim) | none published | whole-run only (§5) |
| Licence | source-available (non-commercial Community, or paid) | GPL-3.0 | source-available, AGPL-3.0 + Commons Clause ([LICENSE](https://raw.githubusercontent.com/lautenberger/elmfire/main/LICENSE.md)) | unstated |
| Adoption | Pyregence; no own validation paper | operational in France (OPEN DFCI) | Pyrecast, CONUS large fires ([repo](https://github.com/lautenberger/elmfire)); Lautenberger 2013, *Fire Saf. J.* 62:289 | FlamMap's algorithm (Finney 2002, *Can. J. For. Res.* 32:1420-1424, doi 10.1139/x02-068, not opened); "illustrative … nothing calibrated" (`firespread.py` module docstring) |
| Role | **bake-off, preferred** | **bake-off** | WUI cross-check | **fallback**, reverse fields |

ELMFIRE is the only source-available code with a structure module found in this review. A semi-physical WUI model integrated with it hindcast the 2017 Tubbs and Thomas fires at >85 % perimeter and ~70 % damaged-house accuracy (Purnomo et al., *Proc. Combust. Inst.* 2024; [Berkeley](https://engineering.berkeley.edu/news/2024/09/new-model-sheds-light-on-how-wildfires-spread-through-communities/)). Whether that model is the one in the public repo is not verified.

**Not shortlisted:**
- **FARSITE/FlamMap** are references only. They are Windows-64 freeware without source, and FARSITE ships only inside FlamMap 6 ([RP-4](https://www.fs.usda.gov/rm/pubs/rmrs_rp004.pdf), [firelab](https://firelab.org/node/994), [firelab](https://firelab.org/media/1003)).
- **Cell2Fire/C2F-W** is GPL-3.0 and "up to 30× faster" than Prometheus, but has no WUI layer and is validated only against Prometheus ([C2F-W](https://github.com/fire2a/C2F-W), [Frontiers](https://www.frontiersin.org/articles/10.3389/ffgc.2021.692706/full)).
- **Prometheus/WISE** (Canadian fuels, no spotting, AGPL-3.0+; [NRCan](https://cwfis.cfs.nrcan.gc.ca/downloads/infographics/en/Infographic_Prometheus_EN.pdf), [WISE](https://github.com/WISE-Developers)) and **WRF-SFIRE** (too costly; [GMD](https://gmd.copernicus.org/articles/4/591/2011/)) do not fit.

## 3. Engine decision: stage-1 gates

Both engines run on the same domain, the consumer-junction hull + 5 km at 30 m.
- **G1 Build (first):** installs from its published package in an isolated env on this box and runs its example.
- **G2 Determinism:** the same inputs and seed give byte-identical arrival rasters.
- **G3 Rates:** head rate of spread for 3-4 FBFM40 models is within 5 % of Behave/pyrothermel (proposed; same equations).
- **G4 Throughput:** ≤ 69 s wall time per **accepted** target-first scenario per worker on 8 workers (5,000 in 12 h). Setup and rejected draws count. Report solve vs setup time, acceptance rate and peak memory.

**Rule:**
1. pyretechnics, if it passes and its licence is accepted (decision 1).
2. Otherwise ForeFire, if it passes.
3. Otherwise the fallback, which must pass G2-G4.

Tie-breaks (not gates) are hourly weather and seeded spotting, which only pyretechnics documents. ELMFIRE stays out of the bake-off. Run out of process, it differs only by its Fortran/MPI build, per-run file I/O and the strictest licence.

## 4. Scenario pipeline

**Location.**
- Only J-\* junctions burn, and every one can: there is no hydrant list (`scripts.eps.real_junctions`).
- The grid is EPSG:5070 at LANDFIRE's 30 m, covering the **consumer-junction hull** (every J-\* a hydrant site) plus a buffer of 2 or 5 km.

**Inputs** are cached outside `data/networks/<net>/scenarios/`, each with a `provenance.json` (URL, parameters, version, date, sha256):
- LF2025 `FBFM40/CC/CH/CBH/CBD` ([ImageServer](https://lfps.usgs.gov/arcgis/rest/services/Landfire_LF2025/LF2025_FBFM40_CONUS/ImageServer); `exportImage` untested) and LF2020 topography;
- `customers_structures.csv.gz`: centroids and areas, no polygons or heights (its section of `DATA_DICTIONARY.md`);
- hourly ASOS wind from a nearby station ([IEM](https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py)), converted 10 m → 20 ft → midflame before φ_w (pyretechnics does this internally, docs §6.2.2);
- gridMET fm100/fm1000/erc as whole years ([gridMET](https://www.climatologylab.org/gridmet.html));
- FPA-FOD 7th ed., `state='KY'` ([MapServer/0](https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_FireOccurrenceCurrentEdition_01/MapServer/0)).

**Target-first sampling** (one seeded draw per scenario):
1. **Target:** a hydrant, stratified over all consumer (J-\*) junctions, and its first-threat step in the episode window. The chain instead draws ignition time uniformly over the day and keeps fires that reach a junction early enough for an engine to draw before the horizon.
2. **Weather day:** a Kentucky FPA-FOD day-of-year from 2005 on, inside 15 Feb-30 Apr or 1 Oct-15 Dec ([KRS 149.400](https://law.justia.com/codes/kentucky/chapter-149/section-149-400/)), with its gridMET moisture and afternoon ASOS hours. ERC (NFDRS model G) is used only to rank days.
3. **Reverse field:** travel time from the target's 300 m disc with the wind reversed (proposed: mAIn's MTT).
4. **Ignition:** drawn from cells whose reverse time fits, weighted by burnable × FPA-FOD human-cause density with bandwidth **≥ ~1.6 km** (FPA-FOD's precision is only a PLSS section). Road and structure weighting follows Maingi & Henry 2007 ([IJWF 16:23-33](https://publish.csiro.au/wf/WF06007)), which studied eastern Kentucky in 1985-2002; transfer elsewhere is assumed.
5. **Forward run:** accepted if it reaches the target. The clock is anchored at first threat, so ignition may precede t = 0 (dt 5 and H 288 kept). Ignition-first sampling fails because a noon fire has ≤ 144 steps left.
6. **Noise:** seeded spotting and rate noise (`spot_seeds` and `correlated_noise` in `firespread.py`, or pyretechnics' `random_seed`). Size comes from the physics, capped only by decision 5.

This is importance sampling, so stamp the acceptance rate and the weights. FSim limits growth to days with ERC ≥ the 80th percentile (1/3/5 h burning periods at the 80/90/97th) and models large fires only ([RDS-2016-0034](https://www.fs.usda.gov/rds/archive/products/RDS-2016-0034/_metadata_RDS-2016-0034.html)). Conditioning on fire weather here is our own choice. In Kentucky, 76 % of fires are contained the same day and 65 % are discovered 12:00-17:59 (FPA-FOD).

**Paired A/B.** Both arms keep each scenario's seed and the chain's damage and response code; only the arrival field differs. Draws the engine needs (weather day, spotting, noise) come from `default_rng([seed, 1])`, so the chain's own stream is untouched. Stratified targets, discovery-hour weighting and Kentucky durations form a separate, unpaired arm.

**Structures and NB1 (stage 2).** Dense developed cells are NB1 (non-burnable). Since LF2023, low-density developed classes carry burnable fuel models (USGS Fact Sheet 2023-3044). Stage 0 tabulates FBFM40 in the network's developed footprint and at building centroids. The layer lets burning structures carry fire across the remaining NB1 cores, with Hamada-type spacing from centroids and areas, cross-checked against ELMFIRE. Without it, fronts stop at the windward edge of town.

**Contract with the env** (unchanged by the engine).
- The env reads the engines' `per_step_requested_lps` (`_fire_request_by_junction`) and `fire.impacts` (leaks and pump outages); `metadata.tier` feeds evaluation strata, so keep it filled.
- Map minutes to steps with the chain's `_step_at` (first step at or after the time). The step counter is not the clock: `ENnextH` stops at intermediate tank events, so the clock falls behind `300 s × step` by up to one interval (see `pattern_index_by_clock` in `EpanetControlEnv`).
- Check peaks as the per-step maximum (`peak_draw_lps` from `scenario_severity`) against the 120 L/s per-node range (`OBS_SEGMENT_RANGES["junction_fire_request"]` in `wds/envs/env.py`) and the 400 L/s total (`FIRE_REQ_SCALE_LPS` in `wds/envs/continuous.py`).

**Constraints.**
- The corpus path comes from `env.inp_path` (`resolve_scenario_path`).
- dt 5 and H 288. The death charge is C × (H − L) with H the scenario's own `horizon_steps` (`EpanetControlEnv.step`), so a corpus with a different H changes the units of every return.
- Keep `demand: {type: none}` (`_reject_unsupported_scenario_fields` raises on anything else) and identical `controls`: both enter `_model_signature`, and only an unchanged signature lets the env reuse the open EPANET project.
- Validate ids: `_apply_fire_uplift` skips unknown junction ids silently.
- A new corpus makes every do-nothing bar, scenario label and checkpoint stale; stamped labels are refused automatically.

**Validation (a check, not a target).**
- Sizes: FPA-FOD.
- Perimeters: NIFC and WFIGS (188 + 246 Kentucky), and MTBS for fires ≥ 500 ac.
- Burn probability: WRC 2nd ed. ([RDS-2020-0016](https://www.fs.usda.gov/rds/archive/catalog/RDS-2020-0016)) is FSim large-fire output at 270 m, spread into developed areas on upsampling. Compare at 270 m and exclude NB1.
- Error bar: 20-310 % mean error, with ±35 % proposed (Cruz & Alexander 2013, *Environ. Model. Softw.* 47:16-28).

## 5. mAIn as fallback

**Keep:** its solver, point sampling, seeded spotting and noise fields, NHDPlus/OSM fetchers and test patterns (`build_graph` through `min_within` in `firespread.py`; `fetch_streams` and `fetch_osm_waterways` in `06b_fire.py`; the test classes in `preprocess/tests/test_firespread.py`). Drop the NLCD fetcher (`fetch_nlcd`) and the KY17-specific scenario code (`06_scenario.py`, and the `fill_site_id` default of `evaluate_sweep`).

**Replace with Rothermel per FBFM40 cell:**
- the NLCD base rates (`fuel_table` in `preprocess/config/pipeline.json`);
- the uncapped ISI wind law `exp(0.05039·U10)`, with φ_w on midflame wind;
- the McArthur slope law `exp(0.069θ)` (Noble, Bary & Gill 1980, *Aust. J. Ecol.* 5:201-203; uncited in the code), with φ_s.

**Constant weather.** The solver is a static Dijkstra with one wind baked into a rotated grid (`Grid` in `firespread.py`), downwind = decreasing row. The fallback therefore uses one wind per scenario and rebuilds the grid each time (`06b_fire.main`). Hourly weather would need FSPro-style re-solves from the burned set (Finney et al. 2011, *Environ. Model. Assess.* 16:153-167, §4).

**Timing.** The 82.0 s (`run_time_s` in `preprocess/validation/fire_report.json`) is the whole `06b_fire.py` run, rendering included. The sweep gives ~52 s of wall time per run (`run_time_s` 134.5 s for 13 seeds on 5 jobs in `fire_sweep.json`).

## 6. Risks
1. **Structure layer.** It has no validated Python implementation, and there are no building polygons or heights.
2. **Hardwood fuels.** In oak shelterwood stands, BehavePlus with FM8/FM9 consistently under-predicted, FM6 over-predicted, and FM11 was most accurate (Brose 2017, informally refereed, [treesearch 53767](https://research.fs.usda.gov/treesearch/53767)). No evaluation of FBFM40 TL2/TL6/TL9 in Kentucky hardwoods was found.
3. **Licences.** pyretechnics and ELMFIRE are source-available with commercial limits. ForeFire and Cell2Fire/C2F-W are GPL-3.0, with no non-commercial restriction.
4. **Demand mapping.** Dispatch delay, residence time and engine count are assumptions of the chain's response layer, bracketed by `scripts/validation/scenario_sensitivity.py` (`fire_impact_chain.md`, Sensitivity).

## 7. Open decisions
1. **Licence:** accept pyretechnics' non-commercial terms, or use GPL engines only.
2. **Ignition site:** decided for the chain: anywhere in the consumer box grown by `ignition_buffer_m`. Burn sites stay consumer junctions.
3. **Junction exposure:** radius R, the structure layer, or both; and the structure separation distance.
4. **NB3 cropland:** GR1 or GR2 by season, and GR2 curing (gridMET has no live fuel moisture).
5. **Tier:** decided: the day's fire-danger class (moisture and wind).
6. **Importance sampling:** the first-threat window, the ERC threshold, and whether to keep the weights.
7. **Hydrant activation:** decided by the chain's response layer (NFPA 1720 response, `site_hours`, 3-12 engines, burned-out sites skipped).
8. **Coverage and hold-out:** the per-hydrant minimum N; eval/stress hold-out by ignition region and/or weather year; whether stress gets a harder tail.
9. **Domain:** a 2 or 5 km buffer, the resolution, and where structure data come from beyond netmatch.

## 8. Staged plan (smallest first)
0. **Fetch and measure.** Cache the inputs. Tabulate FBFM40 in developed cells and at building centroids. Check whether Kentucky FPA-FOD points are finer than PLSS sections.
1. **Bake-off.** Run G1, then G2-G4, on pyretechnics and ForeFire. Build the manifest contract and the target-first sampler, and measure acceptance. If both engines fail, the fallback must pass G2-G4.
2. **Trial corpus with the structure/NB1 layer.** Generate eval, stress and train scenarios in both arms, in a non-canonical directory. Measure:
   - acceptance;
   - per-hydrant coverage (each consumer junction burns ≥ N times in train);
   - per-step peaks against 120/400 L/s;
   - sizes against FPA-FOD;
   - paired arrival times against the ellipse.
3. **RL problem.** Run a do-nothing bar on the trial corpus, and compare survival and band deficit with the ellipse corpus.
4. **Tests.** Arrival determinism, and the engine's arrival at Behave's rates on uniform fuel (as `tests/test_fire_chain.py` does for the ellipse).
5. **More networks.** Prerequisites:
   - an external `.inp` plus an `actuator_spec.yaml` with rated duty and a `verified:` block;
   - the catalog and continuous-spec builders.

   Then validate each against FPA-FOD and NIFC.
6. **Promote.** Make the corpus canonical, then re-measure do-nothing bars and scenario labels before training.

Not verified: no engine was run, and no external URL or NIFC data was opened. References to this repo's code were checked on 2026-12-08; the rest comes from the cited sources. The FPA-FOD tabulations (discovery and containment times, perimeter counts) were not re-derived here.

## 9. Stage 0 (2026-12-09)

**Inputs.** `scripts/data/fetch_landscape.py` writes `data/networks/<net>/landscape/`: LF2025 FBFM40 and LF2020
slope and aspect on LANDFIRE's 30 m grid (EPSG:5070), the ignition box plus 2 km, with each file's sha256.

**Hazard.** `wds/fire/landscape.py` is a minimum-travel-time solver (Finney 2002, FlamMap's algorithm) on those
rasters, built for this stage rather than taken from §2. Each cell spreads at its Behave rate (`surface_fire` for its
fuel, slope and aspect), paths take 48 directions and pay for every cell they cross, and a point is exposed when the
front comes within 30 m of it (the 100 ft home ignition zone). `LandscapeFire.arrival_s` has
`EllipseFire.arrival_s`'s contract (since removed). On uniform fuel it matches the ellipse to 4 % at L/B 1.6 and 6 % at L/B 2.5,
with under 1 % mean bias; a one-cell firebreak holds; a windless fire runs upslope at Behave's head rate
(`tests/test_fire_landscape.py`). Constant weather, surface fire only.

## 10. Town spread and the generator (2026-12-09; the grid and town model are superseded by §11)

**Buildings.** `fetch_landscape.py` also writes `buildings.csv`: the Microsoft Global ML Building Footprints (ODbL) in
the landscape box, each as centroid, area and gap to its nearest neighbour.

**Town spread.** NB1 cells spread by Hamada (1951) with the HAZUS low-wind correction, re-implemented from ELMFIRE's
published equations (`hamada` in `wds/fire/landscape.py`). Each cell uses its 150 m district's mean plan dimension
(√area) and gap. A district whose buildings average more than 30 m apart does not burn (`max_gap_m`). At a 14 m
plan dimension and 10 m gap the head runs 87 m/h in calm, 317 m/h at 6 m/s and 801 m/h at 12 m/s. Downwind, Hamada's rate grows with the gap, because a longer jump outpaces the slower
ignition; that is why `max_gap_m` must bound it. Each cell's ellipse is now general (head, backing, L/B, the ignition
`(head - back) / 2` behind the centre), so Rothermel and Hamada cells share one solver.

**Sampling.** The ellipse's conditioning, without its rejected runs. After the weather, Dijkstra on the transposed
spread graph, from every consumer junction at once, gives every cell's time to reach the network. The ignition is
drawn uniformly over the cells of the ignition box, town included, that reach it early enough. A first version drew a
target junction and then an ignition reaching it (§4 steps 1 and 3-5). That weights the few cells next to each
junction heavily.

**Cropland.** Burning NB3 as cured GR2, as §7.4 read it for the ellipse, is now the default (`cropland_as`), an
assumption for the spring and fall fire seasons, when fields are stubble or fallow.

**Generator.** `build_chain_fire` takes the landscape (`fire.chain.landscape` in the config). Structures in burned town
are lost; vegetation exposure keeps `structure_loss_prob`. `EllipseFire`, `fuel_models` and the replay script are
removed. `figures/fire_dashboard/` draws the burn scars.

## 11. 40 m pixels from 10 m data, and buildings as nodes (2026-12-09)

**Why.** Under one steady wind, a fire on uniform fuel grows an ellipse, at any resolution and in any correct model;
real grass fires do too. At 30 m, LANDFIRE draws the farmland as large uniform blocks and the town as NB1. A finer
grid changes a scar only with finer data, so the fuel is now made at WorldCover's 10 m, with the buildings drawn in. The fire first ran on those 10 m pixels; it now runs on 40 m pixels
for cost (`cell_m`, any multiple of 10 m), and the buildings are nodes of the graph, so they survive the coarsening.

**Inputs.** `fetch_landscape.py` adds `worldcover.tif`, ESA WorldCover 2021 v200 (CC BY 4.0) warped by modal class to
the same box at 10 m (three pixels to a LANDFIRE cell), and `buildings.geojson`, the footprints as polygons (it replaces
`buildings.csv`).

**Fuel.** At 10 m, WorldCover decides what covers a pixel, LANDFIRE which model it burns as: tree cover takes the
timber model (TU, TL) of the nearest LANDFIRE timber cell, grassland and wetland the nearest grass model (GR, GS),
shrubland the nearest shrub model; cropland is `cropland_as` (GR2); built-up, water and bare are non-burnable (`COVER`
in `wds/fire/landscape.py`); footprints are roofs, non-burnable. A 40 m pixel takes the most common of its sixteen;
its slope and aspect are those of the LANDFIRE cell under its centre.

**Buildings.** Each building is a node joined to the 40 m pixels that hold its footprint's 10 m pixels (centre inside,
plus the one under its centroid) or their eight neighbours. Buildings that touch no vegetation pixel catch only from
other buildings. Gaps are the least distance between outlines, sampled every 5 m or closer. In the spread graph:
- the front at a vegetation pixel joined to a building lights it in 1 ms, if the building catches; whether it does is
  drawn per building and fire with `structure_loss_prob` (`catch_seed` in the metadata replays it);
- a burning building lights each vegetation pixel joined to it in Hamada's time to cross a building of its size with no
  gap, at his rate towards that pixel's centre;
- a burning building lights every building within `max_gap_m` in Hamada's time between them: the pitch
  `(a_i + a_j) / 2 + gap` at Hamada's rate for building `i`'s size and the pair's gap, in the bearing between their
  centroids. For a regular array this is Hamada's district rate exactly (`tests/test_fire_landscape.py`).

**Damage.** A service's structure is the building whose centroid is nearest, within 30 m: lost when that building
burns. A service with no building that near keeps the old rule, `structure_loss_prob` when the front comes within 30 m.

**Cost.** The graph is built with Behave per distinct fuel, slope and aspect, then a table lookup per pixel; the CSR
is written row by row without a COO copy.

**What it means.**
- In town, fire moves house to house by Hamada across built-up pixels that do not burn, through yard and tree pixels
  where they are the most common cover, and stops at roads and paving 40 m wide or more.
- Features narrower than half a pixel vanish: a 10 m road or a 15 m tree line is outvoted by what surrounds it. At
  `cell_m: 10` they come back.
- Across farmland a scar is still an ellipse: WorldCover's cropland is one class, burned as one fuel under one wind.
  The remaining causes of irregular scars there are field-by-field crop state (USDA's Cropland Data Layer, 30 m) and
  wind that shifts during the fire.

## 12. Crop fields and hourly wind (2026-12-09)

**Why.** Under one steady wind, a fire on uniform fuel grows an ellipse at any resolution. After §11, cropland was
one fuel (WorldCover's cropland, burned as GR2) and every fire had one wind, so most scars were still ellipses. Two things break that in real fires, and both now come from data: the patchwork of fields, and wind that
turns and gusts during the burning period.

**Crop fields.** `fetch_landscape.py` adds `cdl.tif`, USDA NASS's Cropland Data Layer for 2025 (public domain), which
CropScape clips on LANDFIRE's own grid. A 10 m pixel that WorldCover calls cropland burns as the residue of the crop on its 30 m CDL cell in the fire seasons
(`crop_fuels`, an assumption): corn stover as GR2, soybean stubble, short and sparse, as GR1, winter wheat (sown in
October, green from February) not at all; cropland of any other class as `cropland_as` (GR2).

**Hourly wind.** `fetch_landscape.py` adds `wind.csv`: an ASOS station's (`fire.chain.wind.station`) routine hourly
reports inside Kentucky's fire seasons (15 Feb-30 Apr, 1 Oct-15 Dec; KRS 149.400), from the Iowa Environmental
Mesonet. 10 m speeds become 20 ft by dividing by 1.15, as Behave does (Turner & Lawson 1978). A fire's tier still
draws its wind at ignition; the hours after follow one record (`draw_wind` in `wds/fire/chain.py`): a stretch starting at the ignition's hour of day, every speed
reported, drawn among the 50 (`nearest`) whose first speed is closest to the draw, its speeds scaled to the draw and
its directions as reported (the last one holding through calm). Headings are no longer uniform: they follow the
station's.

**Growth under a changing wind.** Each hour has its own spread graph (one CSR structure; each hour's seconds). The
front grows under hour k's graph from a source joined to every node burned by the hour's start, at 0 s, and to every
node whose best step into it was part-crossed then, in the rest of that step at hour k's rate. That is FSim's restart
from each day's perimeter (Finney et al. 2011), hourly, without losing the steps under way: cutting a steady wind into
120 two-minute periods reproduces the single run to 1e-9 (`tests/test_fire_landscape.py`). The ignition conditioning
keeps one reverse run, each step at its fastest hour's rate, a lower bound on the arrival from every pixel; an
ignition drawn from it is kept if its forward run reaches the network in time, else drawn again. That is still
uniform over the pixels that reach the network, and exact (never redrawn) under a steady wind.

**Cost.** Behave's rates for all fuel, slope and aspect keys are computed at once: the fuel bed, which wind and slope
leave alone, once per fuel model and moisture, the rest on arrays. The graph's layout is packed once per fire and each
hour fills in its seconds; identical hours are built once. The corpus is generated once; training reads it.

**What it means.** Scars bend as the wind turns, finger along corn fields, lag in soybeans and stop at wheat, water
and town ground without fuel. Under a strong, steady wind a large fire is still a long plume, as real ones are.

