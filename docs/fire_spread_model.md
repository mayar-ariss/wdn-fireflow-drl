# Fire-spread model: the landscape-engine plan

> **Status, 2026-12-08.** The generator is the impact chain (`docs/fire_impact_chain.md`): Behave Rothermel spread
> with one fuel model per fire, flat ground and constant wind, plus exposure, damage and response layers. This
> document is the plan for its next hazard: an engine on LANDFIRE fuels whose arrival times replace
> `EllipseFire.arrival_s`, the only hazard output the other layers read. Nothing here is built yet.

Paths without a root are in this repo; `mAIn/` and `netmatch/` are the author's sibling repositories `mAIn` and
`salhab_netmatch`. "Proposed" marks a design choice made here rather than taken from a source.

## Short answer

- **Model:** Rothermel surface spread in its Andrews 2018 form, on LANDFIRE FBFM40 fuels (Scott & Burgan's 40), with an elliptical fire shape. BehavePlus, FlamMap, FARSITE, FSim and WFDSS all use this physics, and every engine shortlisted here implements it ([INT-115](https://research.fs.usda.gov/treesearch/32533), [Andrews](https://research.fs.usda.gov/treesearch/55928), [S&B](https://research.fs.usda.gov/treesearch/9521), [TA1302](https://www.weather.gov/media/wrh/online_publications/TAs/TA1302.pdf), [FSim](https://research.fs.usda.gov/treesearch/39312)).
- **Implementation:** no candidate installs in the training env. The engine runs offline in its own env, and `generate_scenarios.py` only reads the arrival tables it writes. Stage 1 is a bake-off between two engines:
  - **pyretechnics** (preferred): documents time-varying weather, crown fire and seeded spotting.
  - **ForeFire**: GPL-3.0, wheels, the only published speed, operational in France.

  The first to pass the four §3 gates wins. If both pass, pyretechnics wins, provided you accept its non-commercial licence.
- **Fallback:** mAIn's minimum-travel-time (MTT) solver with Rothermel rates and constant weather. **ELMFIRE** is the building-spread cross-check.
- **Sampling:** target-first. Pick the hydrant first, then ignitions that reach it; on Morganfield random ignitions almost never do.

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
