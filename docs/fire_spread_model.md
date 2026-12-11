# Fire-spread model: the landscape-engine plan

> **Status, 2026-12-08.** The generator is the impact chain (`docs/fire_impact_chain.md`): Behave Rothermel spread
> with one fuel model per fire, flat ground and constant wind, plus exposure, damage and response layers. This
> document is the plan for its next hazard: an engine on LANDFIRE fuels whose arrival times replace
> `EllipseFire.arrival_s`, the only hazard output the other layers read.
>
> **2026-12-09.** Stage 0 is done, and an in-repo minimum-travel-time hazard on those fuels exists but is not wired into
> the generator (§9). On real fuels a surface fire exposes 3-6 % as many junctions as the ellipse: the town does not
> burn. No engine from §2 is built.
>
> **2026-12-09, later.** That hazard is now the generator's, with Hamada spread through town on Microsoft building
> footprints, cropland burning as cured GR2, and ignitions drawn over everything that reaches the network (§10).
> `EllipseFire` is removed. The shipped corpus is still the ellipse's until it is regenerated.
>
> **2026-12-09, later still.** Fuel is made at 10 m (WorldCover land cover burning as LANDFIRE fuel models) and the
> fire runs on 40 m pixels of it with LANDFIRE terrain; every building footprint is a node, spreading building to
> building by Hamada pair by pair (§11). §10's district means are gone.
>
> **2026-12-10.** The shipped corpus is now §12's, all three splits regenerated.
>
> **2026-12-09, latest.** Scars were still ellipses across farmland. Each field now burns as its crop leaves it (USDA
> Cropland Data Layer), and the wind changes every hour, following a real fire-season record at Evansville (§12).

Paths without a root are in this repo; `mAIn/` and `netmatch/` are the author's sibling repositories `mAIn` and
`salhab_netmatch`. "Proposed" marks a design choice made here rather than taken from a source.

## Short answer

- **Model:** Rothermel surface spread in its Andrews 2018 form, on LANDFIRE FBFM40 fuels (Scott & Burgan's 40), with an elliptical fire shape. BehavePlus, FlamMap, FARSITE, FSim and WFDSS all use this physics, and every engine shortlisted here implements it ([INT-115](https://research.fs.usda.gov/treesearch/32533), [Andrews](https://research.fs.usda.gov/treesearch/55928), [S&B](https://research.fs.usda.gov/treesearch/9521), [TA1302](https://www.weather.gov/media/wrh/online_publications/TAs/TA1302.pdf), [FSim](https://research.fs.usda.gov/treesearch/39312)).
- **Implementation:** no candidate installs in the training env. The engine runs offline in its own env, and `generate_scenarios.py` only reads the arrival tables it writes. Stage 1 is a bake-off between two engines:
  - **pyretechnics** (preferred): documents time-varying weather, crown fire and seeded spotting.
  - **ForeFire**: GPL-3.0, wheels, the only published speed, operational in France.

  The first to pass the four §3 gates wins. If both pass, pyretechnics wins, provided you accept its non-commercial licence.
- **Fallback:** mAIn's minimum-travel-time (MTT) solver with Rothermel rates and constant weather. **ELMFIRE** is the building-spread cross-check.
- **Sampling:** target-first. Pick the hydrant first, then ignitions that reach it; on Morganfield random ignitions almost never do. (Done in-repo, §10, as one reverse run from every junction at once: a single target concentrates ignitions next to it.)

## 1. Why a landscape engine

The chain burns one fuel model per fire on flat ground under constant wind (`EllipseFire` in `wds/fire/chain.py`). It
burns town and cropland alike, although Morganfield's box is 27 % burnable (§6), so tier 2-3 reach is an upper bound.
An engine on LANDFIRE FBFM40 with terrain and hourly weather fixes the hazard without touching exposure, damage or
response.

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

Both engines run on the same domain, the ky3 consumer-junction hull + 5 km at 30 m (~270k cells).
- **G1 Build (first):** installs from its published package in an isolated env on this box and runs its example.
- **G2 Determinism:** the same inputs and seed give byte-identical arrival rasters.
- **G3 Rates:** head rate of spread for 3-4 FBFM40 models is within 5 % of Behave/pyrothermel (proposed; same equations).
- **G4 Throughput:** ≤ 69 s wall time per **accepted** target-first scenario per worker on 8 workers (5,000 in 12 h). Setup and rejected draws count. Report solve vs setup time, acceptance rate and peak memory.

**Rule:**
1. pyretechnics, if it passes and its licence is accepted (decision 1).
2. Otherwise ForeFire, if it passes.
3. Otherwise the fallback, which must pass G2-G4.

Tie-breaks (not gates) are hourly weather and seeded spotting, which only pyretechnics documents. ELMFIRE stays out of the bake-off. Run out of process, it differs only by its Fortran/MPI build, per-run file I/O and the strictest licence.

## 4. Scenario pipeline on morganfield

**Location.**
- Only J-\* junctions burn, and every one of the 259 can: there is no hydrant list (`consumer_junctions` in `generate_scenarios.py`). Join the `net == "ky3"` rows of `netmatch/results/deposit/nodes.csv` by `node_id` (ids such as `J-1` repeat across networks): all 259 are present with raw coordinates identical to the shipped `.inp`. Use the registered `lon`/`lat` or the EPSG:3090 `x_m`/`y_m` (the `nodes.csv` section of `netmatch/results/deposit/DATA_DICTIONARY.md`; `raw_x_ftus` is EPSG:3091), with no transform.
- Registration shifts ky3 nodes by up to ~25 m (median 7.5 m; `moved_from_start_*` in `netmatch/results/registration.json`), less than one 30 m cell. Shifts elsewhere: ky6 median 1.7 m (max 3.9), ky9 3.1 m (max 5.2), ky10/ky11/ky12/ky15 0.1-0.2 m. "~1 m" is the HARN-to-WGS84 datum vector.
- The grid is EPSG:5070 at LANDFIRE's 30 m, covering the **consumer-junction hull** (all 259 J-\*, every one a hydrant site; bare hull 37.2 km²) plus a buffer: 100.9 km² at 2 km, 243.4 km² at 5 km. The share of the domain within 300 m of a hydrant is not measured yet.
- The netmatch structures (polygon-sized boxes; `snapshot_dir` in `netmatch/scripts/_common.py`) end about 1.5-3.4 km past the node box. Clip the domain to them, or fetch USA Structures.

**Inputs** are cached outside `data/networks/<net>/scenarios/`, each with a `provenance.json` (URL, parameters, version, date, sha256):
- LF2025 `FBFM40/CC/CH/CBH/CBD` ([ImageServer](https://lfps.usgs.gov/arcgis/rest/services/Landfire_LF2025/LF2025_FBFM40_CONUS/ImageServer); `exportImage` untested) and LF2020 topography;
- `customers_structures.csv.gz`: centroids and areas, no polygons or heights (its section of `DATA_DICTIONARY.md`);
- EHR/EVV hourly ASOS wind ([IEM](https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py)), converted 10 m → 20 ft → midflame before φ_w (pyretechnics does this internally, docs §6.2.2);
- gridMET fm100/fm1000/erc as whole years ([gridMET](https://www.climatologylab.org/gridmet.html));
- FPA-FOD 7th ed., `state='KY'` ([MapServer/0](https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_FireOccurrenceCurrentEdition_01/MapServer/0)).

**Target-first sampling** (one seeded draw per scenario):
1. **Target:** a hydrant, stratified over all 259 consumer (J-\*) junctions, and its first-threat step in the episode window. The chain instead draws ignition time uniformly over the day and keeps fires that reach a junction early enough for an engine to draw before the horizon.
2. **Weather day:** a Kentucky FPA-FOD day-of-year from 2005 on, inside 15 Feb-30 Apr or 1 Oct-15 Dec ([KRS 149.400](https://law.justia.com/codes/kentucky/chapter-149/section-149-400/)), with its gridMET moisture and afternoon ASOS hours. ERC (NFDRS model G) is used only to rank days.
3. **Reverse field:** travel time from the target's 300 m disc with the wind reversed (proposed: mAIn's MTT).
4. **Ignition:** drawn from cells whose reverse time fits, weighted by burnable × FPA-FOD human-cause density with bandwidth **≥ ~1.6 km** (FPA-FOD's precision is only a PLSS section). Road and structure weighting follows Maingi & Henry 2007 ([IJWF 16:23-33](https://publish.csiro.au/wf/WF06007)), which studied eastern Kentucky in 1985-2002; transfer to the west is assumed.
5. **Forward run:** accepted if it reaches the target. The clock is anchored at first threat, so ignition may precede t = 0 (dt 5 and H 288 kept). Ignition-first sampling fails because a noon fire has ≤ 144 steps left.
6. **Noise:** seeded spotting and rate noise (`spot_seeds` and `correlated_noise` in `firespread.py`, or pyretechnics' `random_seed`). Size comes from the physics, capped only by decision 5.

This is importance sampling, so stamp the acceptance rate and the weights. FSim limits growth to days with ERC ≥ the 80th percentile (1/3/5 h burning periods at the 80/90/97th) and models large fires only ([RDS-2016-0034](https://www.fs.usda.gov/rds/archive/products/RDS-2016-0034/_metadata_RDS-2016-0034.html)). Conditioning on fire weather here is our own choice. In Kentucky, 76 % of fires are contained the same day and 65 % are discovered 12:00-17:59 (FPA-FOD).

**Paired A/B.** Both arms keep each scenario's seed and the chain's damage and response code; only the arrival field differs. Draws the engine needs (weather day, spotting, noise) come from `default_rng([seed, 1])`, so the chain's own stream is untouched. Stratified targets, discovery-hour weighting and Kentucky durations form a separate, unpaired arm.

**Structures and NB1 (stage 2).** Dense developed cells are NB1 (non-burnable). Since LF2023, low-density developed classes carry burnable fuel models (USGS Fact Sheet 2023-3044). Stage 0 tabulates FBFM40 in the ky3 developed footprint and at building centroids. The layer lets burning structures carry fire across the remaining NB1 cores, with Hamada-type spacing from centroids and areas, cross-checked against ELMFIRE. Without it, fronts driven by S/SW/W winds stop at the windward edge of town.

**Contract with the env** (unchanged by the engine).
- The env reads the engines' `per_step_requested_lps` (`_fire_request_by_junction`) and `fire.impacts` (leaks and pump outages); `metadata.tier` feeds evaluation strata, so keep it filled.
- Map minutes to steps with the chain's `_step_at` (first step at or after the time). The step counter is not the clock: `ENnextH` stops at intermediate tank events, so the clock falls behind `300 s × step` by up to one interval (see `pattern_index_by_clock` in `EpanetControlEnv`).
- Check peaks as the per-step maximum (`peak_draw_lps` from `scenario_severity`) against the 120 L/s per-node range (`OBS_SEGMENT_RANGES["junction_fire_request"]` in `wds/envs/env.py`) and the 400 L/s total (`FIRE_REQ_SCALE_LPS` in `wds/envs/continuous.py`).

**Constraints.**
- The pin is `NETWORKS` in `wds/paths.py`, and the corpus path comes from `env.inp_path` (`resolve_scenario_path`).
- dt 5 and H 288. The death charge is C × (H − L) with H the scenario's own `horizon_steps` (`EpanetControlEnv.step`), so a corpus with a different H changes the units of every return.
- Keep `demand: {type: none}` (`_reject_unsupported_scenario_fields` raises on anything else) and identical `controls`: both enter `_model_signature`, and only an unchanged signature lets the env reuse the open EPANET project.
- Validate ids: `_apply_fire_uplift` skips unknown junction ids silently.
- A new corpus makes every do-nothing bar, scenario label and checkpoint stale; stamped labels are refused automatically.

**Validation (a check, not a target).**
- Sizes: FPA-FOD (Union County p50 8 ac, p90 50 ac, 18 fires).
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
1. **Weak fire landscape.** Morganfield's box is 27 % burnable (62 % NB3, 9 % NB1), and Union County logged 18 fires in 1992-2024. Eastern ky10/11/15 are 94-96 % burnable with 17-47 fires a year (LANDFIRE FBFM40, FPA-FOD). Target-first sampling moves this into the acceptance rate and the weights; stage 2 reports both.
2. **Structure layer.** It has no validated Python implementation, and there are no building polygons or heights.
3. **Hardwood fuels.** In oak shelterwood stands, BehavePlus with FM8/FM9 consistently under-predicted, FM6 over-predicted, and FM11 was most accurate (Brose 2017, informally refereed, [treesearch 53767](https://research.fs.usda.gov/treesearch/53767)). No evaluation of FBFM40 TL2/TL6/TL9 in Kentucky hardwoods was found.
4. **Licences.** pyretechnics and ELMFIRE are source-available with commercial limits. ForeFire and Cell2Fire/C2F-W are GPL-3.0, with no non-commercial restriction.
5. **Demand mapping.** Dispatch delay, residence time and engine count are assumptions of the chain's response layer, bracketed in `fire_impact_chain.md` (sensitivity).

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

## 8. Staged plan (smallest first, all on morganfield)
0. **Fetch and measure.** Cache the inputs. Tabulate FBFM40 in developed cells and at building centroids. Check whether Kentucky FPA-FOD points are finer than PLSS sections.
1. **Bake-off.** Run G1, then G2-G4, on pyretechnics and ForeFire. Build the manifest contract and the target-first sampler, and measure acceptance. If both engines fail, the fallback must pass G2-G4.
2. **Trial corpus with the structure/NB1 layer.** Generate 300 eval, 50 stress and 5,000 train scenarios in both arms, in a non-canonical directory. Measure:
   - acceptance;
   - per-hydrant coverage (each of the 259 consumer junctions burns ≥ N times in train);
   - per-step peaks against 120/400 L/s;
   - sizes against FPA-FOD;
   - paired arrival times against the ellipse.
3. **RL problem.** Run a do-nothing bar on the trial corpus, and compare survival and band deficit with the ellipse corpus.
4. **Tests.** Arrival determinism, and the engine's arrival at Behave's rates on uniform fuel (as `tests/test_fire_chain.py` does for the ellipse).
5. **Other networks, only if the pin widens.** Prerequisites:
   - the pin edit (`NETWORKS` in `scripts/common.py` lists only morganfield; `data/networks` and `data/fireflow` hold only morganfield);
   - an external `.inp` plus an `actuator_spec.yaml` with rated duty and a `verified:` block;
   - onboarding and the catalog and continuous-spec builders.

   Then validate ky15 or ky11 against FPA-FOD and NIFC.
6. **Promote.** Make the corpus canonical, then re-measure do-nothing bars and scenario labels before training.

Not verified: no engine was run, and no external URL or NIFC data was opened. References to this repo's code were checked on 2026-12-08; the hull areas and the netmatch coordinate join were checked when the plan was written; the rest comes from the cited sources. The LANDFIRE and FPA-FOD tabulations (burnable shares, fire counts, sizes, discovery and containment times, perimeter counts) were not re-derived here.

## 9. Stage 0 results (2026-12-09)

**Inputs.** `scripts/data/fetch_landscape.py` writes `data/networks/morganfield/landscape/`: LF2025 FBFM40 and LF2020
slope and aspect on LANDFIRE's 30 m grid (EPSG:5070), the ignition box plus 2 km (584 × 632 cells), with each
file's sha256. This replaces §6's 27 % burnable and 62 % NB3, which came from another LANDFIRE version or box.

| FBFM40 | Ignition box | Consumer catchment points | Consumer junctions | Pumps |
|---|---|---|---|---|
| NB3 cropland | 69.4 % | 7.9 % | 2.3 % | |
| NB1 urban | 8.8 % | 77.3 % | 86.5 % | 4 of 5 (the fifth in NB8 water) |
| Burnable | 21.1 % | 14.8 % | 10.8 % | 0 |

The box's burnable fuel is GR2 11.8 %, TL6 2.8 %, TL2 2.6 %, TL9 1.2 % and GR1 1.2 %. The ground is flat: median
slope 3 %, 99th percentile 17 %, and 73 % of cells have no aspect.

**Hazard.** `wds/fire/landscape.py` is a minimum-travel-time solver (Finney 2002, FlamMap's algorithm) on those
rasters, built for this stage rather than taken from §2. Each cell spreads at its Behave rate (`surface_fire` for its
fuel, slope and aspect), paths take 48 directions and pay for every cell they cross, and a point is exposed when the
front comes within 30 m of it (the 100 ft home ignition zone). `LandscapeFire.arrival_s` has
`EllipseFire.arrival_s`'s contract (since removed). On uniform fuel it matches the ellipse to 4 % at L/B 1.6 and 6 % at L/B 2.5,
with under 1 % mean bias; a one-cell firebreak holds; a windless fire runs upslope at Behave's head rate
(`tests/test_fire_landscape.py`). A fire takes about 3 s. Constant weather, surface fire only.

**Paired on the 300 eval fires** (a replay script, removed with the ellipse): each fire keeps its ignition point
and time, growth stop, wind, heading and tier moisture; only the fuel and the ground change.

| | Ellipse | Landscape, cropland as GR2 | Landscape, cropland non-burnable |
|---|---|---|---|
| Fires that ignite (burnable ignition cell) | 300 | 210 | 93 |
| Fires that expose ≥ 1 consumer junction | 300 | 147 | 69 |
| Junction exposures, all fires | 6,056 | 383 | 160 |
| Junctions exposed, median, tier 1 / 2 / 3 | 2 / 13 / 40 | 1 / 0 / 0 | 0 / 0 / 0 |
| Fires that de-power a pump, tier 1 / 2 / 3 | 2 / 21 / 43 % | 1 / 1 / 0 % | 1 / 0 / 0 % |

**What it means.**
- For a surface fire, the town is an island. 77 % of the exposure points are in NB1 cells, so only the vegetated
  fringe is exposed. The corpus's fire draw and pump outages come almost entirely from burning the town as grass.
- Whether fires reach junctions in town is a structure-ignition question (embers, radiant heat, house-to-house spread:
  §6 risk 2, open decision 3), not a vegetation one. The ellipse corpus is the upper bound and the landscape is the
  lower bound.
- Ignition sampling must change with the hazard: 90 of the 300 eval ignitions fall in NB1 cells, where a surface fire
  cannot start. Target-first sampling (Short answer) is required, not optional.

## 10. Town spread and the generator (2026-12-09; the grid and town model are superseded by §11)

**Buildings.** `fetch_landscape.py` also writes `buildings.csv`: the 6,080 Microsoft Global ML Building Footprints
(ODbL) in the landscape box, each as centroid, area and gap to its nearest neighbour. OpenStreetMap has 1,072 there.
The median footprint is 154 m² and the median gap is 10 m; 84 % of buildings stand within 30 m of another.

**Town spread.** NB1 cells spread by Hamada (1951) with the HAZUS low-wind correction, re-implemented from ELMFIRE's
published equations (`hamada` in `wds/fire/landscape.py`). Each cell uses its 150 m district's mean plan dimension
(√area) and gap. A district whose buildings average more than 30 m apart does not burn (`max_gap_m`). That leaves 9,864
of the 25,488 NB1 cells, 39 %, as town. At a 14 m plan dimension and 10 m gap the head runs 87 m/h in calm, 317 m/h at
6 m/s and 801 m/h at 12 m/s. Downwind, Hamada's rate grows with the gap, because a longer jump outpaces the slower
ignition; that is why `max_gap_m` must bound it. Each cell's ellipse is now general (head, backing, L/B, the ignition
`(head - back) / 2` behind the centre), so Rothermel and Hamada cells share one solver.

**Sampling.** The ellipse's conditioning, without its rejected runs. After the weather, Dijkstra on the transposed
spread graph, from every consumer junction at once, gives every cell's time to reach the network. The ignition is
drawn uniformly over the cells of the ignition box, town included, that reach it early enough. A first version drew a target
junction and then an ignition reaching it (§4 steps 1 and 3-5). That weights the few cells next to each junction
heavily: 90 % of ignitions lay within 240 m of a junction, against 2.1 km for the ellipse. Ignitions now lie a
median 215 m from a junction (ellipse 181 m), 90th percentile 1.7 km (2.1 km), and 23 % in town. A scenario costs about
4.5 s of CPU, 2 s of it building the graph, against G4's 69 s.

**Cropland.** With NB3 unburnable (69 % of the box), fires stay near town: of 200 training-distribution fires, 10 %
ignite more than 1 km from a junction and 40 % in town. Burning it as cured GR2, as §7.4 read it for the ellipse,
gives 26 % and 24 % (the ellipse: 27 % beyond 1 km). That is now the default (`cropland_as`), an assumption for the
spring and fall fire seasons, when fields are stubble or fallow.

**Generator.** `build_chain_fire` takes the landscape (`fire.chain.landscape` in the config). Structures in burned town
are lost; vegetation exposure keeps `structure_loss_prob`. `EllipseFire`, `fuel_models` and the replay script are
removed. `figures/fire_dashboard/` draws the burn scars.

**Results, eval and stress regenerated** (not shipped; `docs/fire_impact_chain.md` has the table):
- Burned area by midnight, median [p10-p90]: tier 1 8 ha [1-39], tier 2 232 [19-772], tier 3 952 [128-3,230],
  stress 3,870 [768-7,050]. Some stress fires reach the landscape's edge, so that is a lower bound.
- Do-nothing collapse is 127 of 300 eval scenarios (42 %), against 99 (33 %) for the ellipse; tier 1 / 2 / 3: 36 / 51
  / 51 %, against 14 / 54 / 62 %. Tier 1 is higher because fires lit in town spread building to building even in
  calm.
- With cropland unburnable (and target-first sampling), fires stayed in and around town, and collapse was 64 %, from
  burned town's lost structures.

**What it means.**
- Scars follow the ground: fires run across stubble, slow in woodland, stop at water and roads, and burn through
  town building to building.
- Cropland is the assumption that sets where fires come from; the town assumptions set how much a fire that arrives
  costs. `docs/fire_impact_chain.md` Sensitivity brackets both.
- Tier-1 town fires are the least plausible: a calm, humid day still burns town at about 90-130 m/h. Real departments
  contain most such fires, and nothing in the chain lets engines slow the front.

## 11. 40 m pixels from 10 m data, and buildings as nodes (2026-12-09)

**Why.** Under one steady wind, a fire on uniform fuel grows an ellipse, at any resolution and in any correct model;
real grass fires do too. At 30 m, LANDFIRE draws the farmland as large uniform blocks (the largest NB3 patch is
1,772 ha) and the town as NB1. A finer grid changes a scar only with finer data, so the fuel is now made at
WorldCover's 10 m, with the buildings drawn in. The fire first ran on those 10 m pixels; it now runs on 40 m pixels
for cost (`cell_m`, any multiple of 10 m), and the buildings are nodes of the graph, so they survive the coarsening.

**Inputs.** `fetch_landscape.py` adds `worldcover.tif`, ESA WorldCover 2021 v200 (CC BY 4.0) warped by modal class to
the same box at 10 m (three pixels to a LANDFIRE cell, 1,896 × 1,752), and `buildings.geojson`, the 6,080 footprints as
polygons (it replaces `buildings.csv`). The LANDFIRE layers are byte-identical to §9's.

| WorldCover | Share | LANDFIRE under it |
|---|---|---|
| Cropland | 67.2 % | 91 % NB3 |
| Tree cover | 19.5 % | 65 % timber litter, 16 % grass, 7 % NB1 |
| Grassland | 9.1 % | 66 % grass, 22 % NB1 |
| Water | 2.3 % | 93 % non-burnable |
| Built-up | 1.4 % | 83 % NB1 |
| Bare | 0.5 % | 55 % grass, 27 % non-burnable |

LANDFIRE calls 6.9 % of the box NB1; WorldCover calls 1.4 % built-up. Most of the town is yards and trees.

**Fuel.** At 10 m, WorldCover decides what covers a pixel, LANDFIRE which model it burns as: tree cover takes the
timber model (TU, TL) of the nearest LANDFIRE timber cell, grassland and wetland the nearest grass model (GR, GS),
shrubland the nearest shrub model; cropland is `cropland_as` (GR2); built-up, water and bare are non-burnable (`COVER`
in `wds/fire/landscape.py`); footprints are roofs, non-burnable. A 40 m pixel (474 × 438 of them) takes the most common
of its sixteen; its slope and aspect are those of the LANDFIRE cell under its centre. Fuel ends up GR2 76 %, TL2 9.1 %,
TL6 5.4 %, TL9 3.5 %, GR1 1.0 %, roof 0.1 %, other non-burnable 3.9 %.

**Buildings.** Each building is a node joined to the 40 m pixels that hold its footprint's 10 m pixels (centre inside,
plus the one under its centroid) or their eight neighbours: two per building at the median, four at p90. 574 buildings
touch no vegetation pixel; they catch only from other buildings. Gaps are the least distance between outlines, sampled
every 5 m or closer: 7,508 pairs lie within 30 m (median gap 16 m), and 5,127 buildings have a neighbour that close. In
the spread graph:
- the front at a vegetation pixel joined to a building lights it in 1 ms, if the building catches; whether it does is
  drawn per building and fire with `structure_loss_prob` (`catch_seed` in the metadata replays it);
- a burning building lights each vegetation pixel joined to it in Hamada's time to cross a building of its size with no
  gap, at his rate towards that pixel's centre;
- a burning building lights every building within `max_gap_m` in Hamada's time between them: the pitch
  `(a_i + a_j) / 2 + gap` at Hamada's rate for building `i`'s size and the pair's gap, in the bearing between their
  centroids. For a regular array this is Hamada's district rate exactly (`tests/test_fire_landscape.py`).

**Damage.** A service's structure is the building whose centroid is nearest, within 30 m: lost when that building
burns. A service with no building that near keeps the old rule, `structure_loss_prob` when the front comes within 30 m.

**Cost.** A fire's graph has 9.2 M edges (207,612 pixels, 48 directions, plus the building edges). Building it takes
0.8 s (Behave per distinct fuel, slope and aspect, 9,776 keys, then a table lookup per pixel; the CSR written row by
row without a COO copy); the reverse field 0.2 s and the forward run 0.04 s; peak memory 0.4 GB. Loading the landscape
takes 2 s. The 350 eval and stress scenarios generate in 2.5 min on 8 workers. The same code at 10 m: 149 M edges, a
fire in about 11 s, 4.3 GB.

**Results, eval and stress regenerated** (not shipped; `docs/fire_impact_chain.md` has the table): burned area by
midnight, median, tier 1 / 2 / 3 1.8 / 352 / 3,053 ha, stress 6,578; do-nothing collapses on 75 of 300 eval scenarios
(tier 1 / 2 / 3: 10 / 37 / 57 %) and 36 of 50 stress, against 99 (14 / 54 / 62 %) and 34 for the ellipse. §10's high
tier-1 collapse is gone: building by building with a 0.1 catch chance, a calm-day fire in town stays small.

**What it means.**
- In town, fire moves house to house by Hamada across built-up pixels that do not burn, through yard and tree pixels
  where they are the most common cover, and stops at roads and paving 40 m wide or more.
- Features narrower than half a pixel vanish: a 10 m road or a 15 m tree line is outvoted by what surrounds it. At
  `cell_m: 10` they come back.
- Across farmland a scar is still an ellipse: WorldCover's cropland is one class, burned as one fuel under one wind.
  The remaining causes of irregular scars there are field-by-field crop state (USDA's Cropland Data Layer, 30 m) and
  wind that shifts during the fire.

## 12. Crop fields and hourly wind (2026-12-09)

**Why.** Under one steady wind, a fire on uniform fuel grows an ellipse at any resolution. After §11, 76 % of the
landscape was one fuel (WorldCover's cropland, burned as GR2) and every fire had one wind, so most scars were still
ellipses. Two things break that in real fires, and both now come from data: the patchwork of fields, and wind that
turns and gusts during the burning period.

**Crop fields.** `fetch_landscape.py` adds `cdl.tif`, USDA NASS's Cropland Data Layer for 2025 (public domain), which
CropScape clips on LANDFIRE's own grid. In the box it is corn 41 %, soybeans 21.5 %, deciduous forest 8.3 %,
grass/pasture 7.9 %, developed open space 4.4 %, woody wetland 3.2 %, double-crop wheat/soybeans 2.9 %. A 10 m pixel
that WorldCover calls cropland burns as the residue of the crop on its 30 m CDL cell in the fire seasons
(`crop_fuels`, an assumption): corn stover as GR2, soybean stubble, short and sparse, as GR1, winter wheat (sown in
October, green from February) not at all; cropland of any other class as `cropland_as` (GR2). At 40 m the fuel is
GR2 52 %, GR1 22 %, unburnable crops 2.8 %.

**Hourly wind.** `fetch_landscape.py` adds `wind.csv`: Evansville Regional's (EVV, an ASOS 50 km north-east; Henderson's EHR
is nearer but its record was not checked) routine hourly reports from 2005 to 2025 inside Kentucky's fire seasons (15 Feb-30 Apr, 1 Oct-15 Dec;
KRS 149.400), 76,149 reports, 0.5 % without a speed, from the Iowa Environmental Mesonet. 10 m speeds become 20 ft by
dividing by 1.15, as Behave does (Turner & Lawson 1978). Over 4 hours the wind turns a median 30° / 20° / 10° at tier-1 / 2 / 3
speeds, 110° / 60° / 50° at the 90th percentile. A fire's tier still draws its wind at ignition; the hours after
follow one record (`draw_wind` in `wds/fire/chain.py`): a stretch starting at the ignition's hour of day, every speed
reported, drawn among the 50 (`nearest`) whose first speed is closest to the draw, its speeds scaled to the draw and
its directions as reported (the last one holding through calm). Headings are no longer uniform: they follow the
station's, mostly from the south-west. Only 29 fire-season hours reach the stress tier's 12-16 m/s, so stress fires
scale stronger records' speeds up.

**Growth under a changing wind.** Each hour has its own spread graph (one CSR structure; each hour's seconds). The
front grows under hour k's graph from a source joined to every node burned by the hour's start, at 0 s, and to every
node whose best step into it was part-crossed then, in the rest of that step at hour k's rate. That is FSim's restart
from each day's perimeter (Finney et al. 2011), hourly, without losing the steps under way: cutting a steady wind into
120 two-minute periods reproduces the single run to 1e-9 (`tests/test_fire_landscape.py`). The ignition conditioning
keeps one reverse run, each step at its fastest hour's rate, a lower bound on the arrival from every pixel; an
ignition drawn from it is kept if its forward run reaches the network in time, else drawn again. That is still
uniform over the pixels that reach the network, and exact (never redrawn) under a steady wind.

**Cost.** An hour's graph takes about 0.3 s, mostly the step costs on 48 directions. Behave's rates for the
16,995 fuel, slope and aspect keys take 0.01 s, all at once: the fuel bed, which wind and slope leave alone, once
per fuel model and moisture, the rest on arrays. The graph's layout is packed once per fire and each hour fills
in its seconds; identical hours are built once. A training scenario, 2-8 h of growth, takes 1-4 s and about
1 GB; a stress scenario, up to 16 h, up to 1.5 GB. The corpus is generated once; training reads it.

**Results** (shipped 2026-12-10; `docs/fire_impact_chain.md` has the table): eval's burned area by
midnight, median, tier 1 / 2 / 3 1.9 / 172 / 1,392 ha, stress 5,416, against 1.8 / 352 / 3,053 and 6,578 under §11's
steady wind and uniform cropland; do-nothing collapses on 69 of 300 eval scenarios (tier 1 / 2 / 3: 8 / 39 / 47 %)
and 27 of 50 stress. An ignition took at most 6 draws (90th percentile 2).

**What it means.** Scars bend as the wind turns, finger along corn fields, lag in soybeans and stop at wheat, water
and town ground without fuel. Under a strong, steady wind a large fire is still a long plume, as real ones are.

