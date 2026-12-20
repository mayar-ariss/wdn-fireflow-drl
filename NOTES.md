# wdn-fireflow-drl: project notes

Deep reinforcement learning control of one Kentucky water distribution network (Morganfield Water Works, WDSRD
`ky3`) under wildfire fire-flow demand. EPANET, driven through WNTR's toolkit, simulates a 24 h day at 5-minute
control steps; a PPO agent (JAX/Flax) commands the pump speeds and PRV setpoints of a shipped pump + PRV design, on
a multi-discrete or a continuous action track, and is scored against the do-nothing operation of that design on a
fixed corpus of generated fire scenarios. Code: `wds/` (environment, scenario specs), `rl/` (PPO, networks), `scripts/` (data pipeline, training, evaluation), `figures/`, `tests/`.
Data lives under `data/`; the trainers write to `runs/morganfield/` and create it when missing.

## 1. Scope and the network pin

- `morganfield` is the only network: `wds.paths.NETWORKS = frozenset({"morganfield"})`. `_assert_pinned_network`,
  `_guard_network_path`, `network_name_from_inp`/`_from_config`, `resolve_spec_dir` and `make_env` reject any `.inp`
  stem or `data/networks/<name>/` path outside that set. Never weaken these guards.
- The pin checks membership; agreement is separate. `resolve_scenario_path` derives the corpus from the config's own
  `env.inp_path` and raises when an explicit `scenarios.<split>_path` names another network; `resolve_labels_path`
  does the same for `labels_path`. Route every corpus and label read through them.
- Widening takes the name in `wds.paths.NETWORKS` and the network's `data/networks/<name>/` directory (isolators
  are marked by `role` in its `actuator_spec.yaml`), plus the network tuples in `tests/`. `compute_scenario_baselines.py`
  applies one `POSTURE_DELTA_M` to every network.

## 2. Network model and data

- There is one model file, `data/networks/morganfield/morganfield.inp`. Nothing in this repo strips actuators from a
  model or rebuilds one.
- `data/networks/morganfield/morganfield.inp` is the shipped actuated design that the env, catalog builders and
  scenario generator read: 298 junctions (259 `J-*`, 5 `I-*` pump flanges, 17 `MA_*` + 17 `MB_*` split nodes),
  tanks T-1..T-3, reservoirs R-1..R-3, 5 pumps, 7 PRVs, no controls, `UNITS GPM`, `DEMAND MULTIPLIER 1`, and the synthetic
  demand baked in. Pipe `P-22_A` carries a real minor loss K = 14.5.
- Demand is fixed data in the shipped `.inp`: base demands times one 5-min pattern per junction, a realization of
  `../salhab_tunable`'s generator (never `salhab_data`'s zone templates) keyed to its id `Network-KY3`, seed 0,
  reallocated over every junction by pipe length with the total conserved.
  Nothing in this repo regenerates it: changing demand makes a new model and stales every bar, label and run.
- The generator (`cl_wdn`) is a top-down cyclostationary NORTA model (Kossieris et al. 2019) with skewed-Gaussian
  category shapes of SIMDEUM lineage, per-node phase jitter, log-normal AR(1) noise and a CV aggregation scaling law.
- Categories (shape only, never magnitude) come from `data/fireflow/classes_morganfield.json`, flanges residential;
  `figures/fig1/make_fig1a.py` reads it to colour the demand traces. Level comes only from base demand and
  `[OPTIONS] DEMAND MULTIPLIER`.
- `classes_morganfield.json` has no producer in this tree (a fixed input). `theory_morganfield.json` and
  `morganfield.json` are reference data from the removed fire-flow capacity scripts (in git history); nothing reads
  them.
- Tanks start full: the shipped `.inp` carries `init_level = max_level`, and the env accepts only
  `initial_tank_mode: full` (`tests/test_tanks_start_full.py`). Storage stress must come from the scenarios.
- Band [25, 55] m (`service_pressure_min_m`, `service_pressure_max_m`); PDA always, with
  `pda_required_pressure 25.0`, `pda_minimum_pressure 0.1`, `pda_pressure_exponent 0.5` (env defaults match; the
  config sets all three), so the floor is delivery physics as well as scoring.
- The `J-*` rule: score, terminate and place fire only on `J-*` junctions (`scripts.eps.real_junctions`,
  one prefix test); the rest are flanges and split nodes. Traps: an elevation
  test is not equivalent (the flanges sit at 105.0-144.3 m), and flange demand is a reallocation artifact, not service.
  The scored set is `specs/customer_junctions_all_j.json` (all 259) in `env_hinge.yaml`;
  `specs/customer_junctions.json` (249 `J-*` with peak demand > 0) feeds the test env and the graph spec's
  `critical_mask`. Termination excludes pump/valve I/O nodes.
- The shipped design is provisional and produced outside this repo; nothing here places, sizes or re-verifies one.
  `actuator_spec.yaml` lists 12 actuators: source pumps `PU_P-151`, `PU_P-290`, `PU_P-346`, `PU_P-359` (35.35 m
  shutoff), in-line booster `PU_P-173` (10 m); PRVs `PRV_P-127_B` 32.0 m, `PRV_P-22` 45.0, `PRV_P-231` 30.0,
  `PRV_P-39` 25.0, `PRV_P-86` 42.5; isolators `PRV_P-341`, `PRV_P-342` at 500 m, held closed and excluded from every
  action space (10 commandable). Its `verified:` block records 25.089-53.640 m on 289/289 steps, so a scoring floor
  above 25.089 m breaches the contract with no fire at all.
- Pump curves are `H(Q) = H0 (1 - (Q/Qr)^2)`, H0 the shutoff head, Qr = 2 x the RATED duty `design_flow_lps`;
  `measured_peak_flow_lps` is diagnostic. Never derive a curve from achieved flow (a weaker pump achieves less, which
  weakens the next curve). Movable settings may be fire-blind; fixed hardware (valve diameters) must pass fire flow.
  A passively fire-resilient design leaves no control problem. A device idle on the design day can carry fire flow.
  Detect a dead pump by flow, never by status (a pump at shutoff head reads OPEN with |Q| ~ 1e-8).
- Drop-in contract for a replacement design: `<net>.inp` plus `actuator_spec.yaml` with `isolat` in every isolator
  role (catalog builders drop those and any PRV set above 200 m) and a `verified:` block. The env takes every pump
  and every PRV of the `.inp`, in file order.
- After a design change, in order, with `PYTHONIOENCODING=utf-8 PYTHONUTF8=1`: edit `specs/observation_map.json`
  and `specs/customer_junctions*.json` by hand if actuator counts or the junction set changed (no script writes them
  now; the removed onboarding script is in git history); `export_graph_spec.py`; `build_catalog.py`;
  `build_continuous_spec.py`; a new corpus if the `J-*` set or coordinates moved, then
  `compute_scenario_baselines.py`; new bars. Every bar, label, checkpoint and figure
  from the previous design is stale.
  The regeneration commands:

  ```bash
  python scripts/data/export_graph_spec.py --inp data/networks/morganfield/morganfield.inp \
      --obs-map data/networks/morganfield/specs/observation_map.json   # specs/graph_spec.json
  python scripts/data/build_catalog.py             # specs/multi_discrete
  python scripts/data/build_continuous_spec.py     # specs/continuous
  ```

## 3. Fire scenarios

- One fire model, the impact chain (`wds/fire/chain.py`, `docs/fire_impact_chain.md`); the circular front and its
  corpus were removed on 2026-12-07 (in git history before that). Parameters live in `fire.chain`, each marked SOURCED
  or ASSUMPTION in `data/networks/morganfield/scenario_config.yaml`, the only copy.
- Hazard: minimum travel time on 40 m pixels (`cell_m`; `wds/fire/landscape.py`), each the most common fuel of its 10 m
  pixels: WorldCover land cover burning as the nearest LANDFIRE fuel model of its family, with LANDFIRE terrain; every
  Microsoft building footprint is a node of the graph. Vegetation spreads at
  Behave's Rothermel rate (`wds/fire/surface.py` matches compiled Behave to 1e-9); a building catches from the front
  with `structure_loss_prob` and lights buildings within 30 m by Hamada; each crop field burns as the CDL's crop leaves
  it (corn GR2, soybeans GR1, winter wheat not at all). The wind changes hourly, following a real fire-season record
  at EVV (`fire.chain.wind`); the front grows hour by hour from where it stood. A fire's graph is 9.2 M edges per hour
  of wind: a scenario takes 1-4 s and ~1 GB (a 16-h stress fire 1.5 GB). The tier is drawn first (`tier_distribution` 0.5 /
  0.35 / 0.15) and is the day's fire-danger class (moisture D3L3 / D2L2 / D1L1, 20-ft wind 1-4 / 4-8 / 8-12 m/s), not
  a size. The ignition is uniform in the consumer box + 2 km, town included, among the pixels whose fire reaches a
  junction in time (the ellipse's conditioning: one reverse run at each step's fastest hour, then a forward check).
- The shipped corpus is the landscape's (2026-12-10). Labels and bars from the ellipse corpus are stale: recompute
  them (train on the MIT server). On the landscape, do-nothing collapses on 23 % of eval (69 of 300), against 33 %.
- Exposure and damage: a junction serves its base-demand share of the system's 2,221 connections (EPA SDWIS,
  KY1130293); its services lie along the nearer half of each pipe it ends (demand is allocated by length); each is lost when the building with the nearest centroid within 30 m burns, or, with no building that near, with `structure_loss_prob` (0.1, unsourced) when the front reaches its spot. A lost
  service is a meter-limited emitter (20 gpm at 15 psi) until isolated and stops consuming domestic demand. Pumps lose
  power from the front's first contact with the 100 m disk around them (exact, not sampled). Buried mains are not damaged. `[COORDINATES]` are feet (x 0.3048).
- Response: engines draw the ISO needed fire flow (500 gpm = 31.5451 L/s) in fire-arrival order, at most `n_engines`
  sites at once (3-12, drawn per scenario), after an 8-14 min response, 1-3 h per site. A site whose structures burned
  out before an engine was free is skipped, so no engine starts more than 2 h after the front. The per-step profile `per_step_requested_lps` is authoritative:
  an unscripted step has no fire, although every burst carries `t_end_step: 288`
  (`tests/test_fire_profile_authoritative.py`).
- `fire.impacts` (leaks, pumps) is applied by the env each step between the action and the solve
  (`EpanetControlEnv._apply_impacts`); a de-powered pump's command is held in `catalog.write_setting` and restored.
  EPANET 2.2 keeps reporting a zeroed emitter's last flow in `EN.DEMAND`, so isolation writes a 1e-9 coefficient and
  resets restore emitters before `ENinitH`.
- The env divides injected fire by the demand pattern (floored at 0.05) and the demand multiplier, so EPANET applies
  the absolute flow (`tests/test_fire_multiplier_compensated.py`). Scenario ids repeat across corpora; only content
  hashes tell corpora apart.
- Corpus `data/networks/morganfield/scenarios/{train,eval,stress}/`: 5000 / 300 / 50, seed 42 (split offsets
  0 / 10000 / 20000), 288 five-minute steps. It reproduces byte for byte with
  `python scripts/data/generate_scenarios.py --config data/networks/morganfield/scenario_config.yaml` (2 h on 6 laptop
  workers; the bytes do not depend on the worker count, or on the x86 machine: the generator keeps numpy and
  OpenBLAS off AVX-512, whose rounding moved one stress fire's burned area by 2 pixels). The stress split replaces `fire` keys through `generation.stress_overrides` (top danger class,
  12-16 m/s wind, 8-16 h of growth; damage and response stay at their training values). Do-nothing (`eval_baselines.py`
  on `h1_bar`) collapses on 69 of 300 eval and 27 of 50 stress scenarios (99 and 34 on the ellipse). One-at-a-time sensitivity,
  on the ellipse corpus (`scripts/validation/scenario_sensitivity.py`, `docs/fire_impact_chain.md`): the fuel mix moves collapse 11-37 %,
  growth duration 22-37 %, site hours and engine count about ±4 points, the damage parameters at most 1.5; a
  de-powered pump station collapses every do-nothing episode within 3 h. A 14 m PDA threshold instead of 25 m adds 6
  eval collapses and raises fire delivery from 0.943 to 0.956.
- Each split also holds `scenarios.jsonl` and `fire_manifest.csv` (one row per scenario: fire and impact summary).
- `generate_scenarios.py` writes `scenario_severity.json` per split, stamped with the split's `corpus_hash`, and
  `corpus.json` (config hash, library versions, split hashes); readers refuse a severity or `scenario_labels.json` of
  another corpus (`wds.scenarios.library.load_stamped`). Severity holds `peak_draw_lps` (from the per-step profile,
  never the metadata plateau or `t_end_step`) and `conveyance_limited`, a volume certificate (fire + base demand over
  the burn window against usable storage + source supply, no hydraulic solve, margin 1.0). 1 train, 0 eval and 2
  stress scenarios are conveyance-limited; elsewhere a collapse fails on head, not volume; and since the env terminates on negative pressure,
  never on unmet fire demand, unservable is not unsurvivable.
- Never label infeasibility with an "open every valve, pumps at max" posture (opening raises friction through shared
  mains and drains storage), and never filter training scenarios on `rescuable`, which a posture defines.
- `scenario_labels.json` (`compute_scenario_baselines.py`) is not shipped and must be computed for this corpus
  before any config that reads it is trained.
- `docs/fire_spread_model.md` plans an external landscape engine; §9-10 there record the in-repo landscape hazard
  that replaced the ellipse, and what it changed.

## 4. Environment and reward

`wds.envs.env.make_env(cfg)` builds `WDSEnv` (Gymnasium; `env.core` is `EpanetControlEnv`) and refuses an env key
that is neither consumed there nor an `EpanetControlEnv.__init__` parameter, so a removed knob cannot run silently as
its default. `make_continuous_env` wraps it for the continuous track; `VectorEnv` runs one env per subprocess without
autoreset. The core's `step()` takes no action: the wrappers write settings through `catalog.write_setting` first.

There is one env config, `env_hinge.yaml`: hinge weight 1.0, clip 30, charge 25, the 259-junction set, three env
flags, obs norm on.

- The objective is collapse avoidance by keeping pressures in band; fire is the disturbance. The hinge pays exactly that:
  `r = -w_b * sum_j w_j h(p_j) / sum_j w_j`, `h(p) = min(cap, max(0, 25 - p)) + min(cap, max(0, p - 55))`,
  `w_j` = base + fire demand at the step (floor 0.01 L/s), cap 25 m. It is zero iff every scored junction is in band,
  so the design at a = 0 is the quiet-day argmax; fire enters through the weights. `band_fraction` and the fire
  delivery ratio are reported, never paid.
- Absorbing charge: live raw reward is clipped to +-`step_penalty_clip` (default 30) and every early termination pays
  `absorbing_charge_per_step` (default: the clip) `x max(1, H - step)` once, H the scenario's own `horizon_steps`.
  `_assert_absorbing_dominance` raises unless the charge is at least `min(clip, w_b x hinge_cap_m)`. `WDSEnv` applies `reward_scale` (0.1).
- Return units are set by `reward_scale`, weight, cap, scored set, clip, charge C, horizon H (a death costs
  C x (H - L)), the deadband, the env flags and the PDA parameters. Change any and re-measure the bar;
  never convert. A truncated-horizon corpus keeps its parent's ids and is a different unit. A rate conditioned on
  survival (fire delivery ratio) favours the arm that dies soonest: report the fire-step count beside it.
- Observation `specs/observation_map.json`, obs_dim 628: `junction_service[0:298]` (m), `tank_levels[298:301]`,
  `tank_level_deltas[301:304]`, `time_features[304:306]`, `pump_speeds[306:311]`, `pump_status[311:316]`,
  `valve_settings[316:323]`, `valve_status[323:330]`, `junction_fire_request[330:628]` (L/s). The continuous wrapper
  appends, in `specs/continuous` 649: `actuator_delta` x5, `fire_active`, `tank_state` 6, `fire_phase` 4,
  `prv_regime` 5 (needs `action_space.extra_features: true`). That subfolder holds only its observation map and
  `action_spec_cont.json`; the graph (`rl.model_factory.graph_spec_file`), scored sets and catalogs exist once, in
  `specs/` and `multi_discrete/`.
- `validate_observation_contract` raises at the first reset when a map's segment counts do not match the loaded model
  (fill sites truncate silently). Regenerate specs; never borrow a map from another design.
- Only `valve_settings` is scaled at source (clipped, `_PRV_OBS_RANGE` (10, 80)). Opt-in `env.observation_norm.enabled`
  (on in `env_hinge.yaml`) maps each segment through `OBS_SEGMENT_RANGES` (`junction_service` (-5, 55): 25 m -> 0,
  55 m -> 1) and clips; it changes the MDP and is stamped as `observation_norm_fingerprint` (`"none"` when off).
- Continuous action: a slew-limited POSITION referenced to the design, never a delta (a delta turns any constant output
  into an integrator). `target = clip(design + a * scale, lo, hi)`, `scale = max(hi - design, design - lo)` (20 m on
  every PRV); the env moves each setting toward its target by at most 2.6 m (PRV) or 0.06 (pump) per step. a = 0 is
  the design and a fixed point. Ranges come from the screened `multi_discrete` catalog: rebuild continuous specs
  after any catalog rebuild. Pumps have `design == hi == 1.0` (downward authority only); `specs/continuous` drops them.
  `action_space.deadband` changes the MDP and is stamped.
- MD catalog: `specs/multi_discrete/` (pumps 0.85-1.0 by 0.05; PRVs a uniform 2.5 m ladder over design +-20 m, every
  gap within `valve_max_delta` 2.6), clipped to [2, 60] m. It drops isolators and open-by-design valves (above 60 m);
  PRVs are the only valves.
- After any catalog rebuild run the viability screen (each level alone from the design, one step, no fire; termination
  or min service pressure < 10 m prunes it; the design setpoint is never pruned) and a rate-limit reachability BFS,
  and read them together per head: a head is dead with at most one REACHABLE level. `build_catalog.py` does both.
- `info["action_mask"]` is advisory: the policy enforces it, baselines bypass it, hold (index 0) is always valid. The
  dwell gate is skipped whenever `service_min_pressure_m < emergency_bypass_head_m`, whatever
  `emergency_delta_multiplier` says; `h1_bar.yaml` sets 25.0. Dwell is no realism guarantee during a collapse.
- `wds.envs.catalog.write_setting` gives a PRV `EN_SETTING` only (`STATUS=OPEN` stops it regulating) and a pump STATUS
  before SETTING. The model is in GPM units: toolkit values convert to SI exactly once; WNTR writes convert themselves.
- `terminated` = `pressure_invalid`, `pda_failure` or `terminate_below_m` (0 m); `truncated` = the 288-step horizon,
  or a solver failure under `solver_failure_is_truncation` (no charge). The trainers fold truncated into done and GAE
  zeroes the bootstrap there. With `ppo.bootstrap_truncation: true` both trainers add `gamma * V(final_obs)`
  only on `info["solver_failure_truncated"]` rows, never on the horizon (the day ends; the clock is observed). They
  refuse the env flag without the bootstrap. Under a reward bounded above,
  an uncharged and unbootstrapped exit makes ending the episode optimal.
- `ppo.reward_clip` (default 10.0, null disables) clips return-normalised live rows only; terminal rows enter the buffer
  at full size (`metrics.jsonl`: `reward_clip_live_events`, `reward_clip_terminal_over`).
- Known limitation, the step counter is not the clock: `ENnextH` stops at intermediate tank events, so a step can
  advance less than 5 min and the last step lands before 24 h; the rate limit is per step. Hinge weights use the clock;
  `pattern_index_by_clock` does so for fire injection and `solve_final_step` solves the last step instead of
  re-scoring the previous one (both default off, both stamped). A step spanning exactly one interval is not implemented.
- Reset reuse (unchanged model signature): `ENinitH(10)` re-initialises link flows (flag 0 warm-starts from the last
  episode), base demands are restored (fire mutates them), actuators are rewritten, per-episode state is cleared, and
  the status report is off via `EN_setstatusreport` on the project handle. Hold-only or single-episode reuse tests
  cannot expose a leak: drive actuators off-hold and replay a multi-episode sequence against fresh single episodes
  (`tests/test_reset_reuse.py` pins the non-hold leak and spies the `ENinitH` flag).

## 5. Training

- Multi-discrete: `python scripts/train_ppo.py --config data/networks/morganfield/configs/h1_bar.yaml`.
  Continuous: `python scripts/train_ppo.py --config data/networks/morganfield/configs/h1_prv_hinge.yaml
  --num-envs 12 --seed <s>` (hinge objective, PRVs only). `--config` is required. For concurrent runs set
  `OMP_NUM_THREADS=2` and `XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"`; stagger them.
- `--num-envs` and `--max-env-steps` fold into the hashed config and the run's `config.yaml`, not the source YAML: read
  width and budget from the run dir. Batch width is a hyperparameter; never pool seeds across widths.
- Configs with `scenario_sampling.labels_path` need `scenarios/train/scenario_labels.json`, which is not in the tree:
  run `compute_scenario_baselines.py --network morganfield` first (the trainers raise without it, and on a missing train corpus). That
  script scores do-nothing under `h1_bar.yaml` (env_hinge dynamics) and a -5 m posture; the continuous
  probe falls back to its `dn_return` only when the run-start reference fails. The continuous trainer promotes top-level `scenario_sampling` to
  `scenarios.sampling` (`oversample: deaths` default, `tier_exclude`, `exclude_conveyance_limited` default off; set it
  explicitly so it enters `train_hash`). The MD trainer's `oversample` default is `rescuable`. The scenario cursor is a shuffled
  sweep reseeded per pass (`collection.scenario_shuffle: false` keeps file order).
- The continuous policy starts at the design (the mean head is initialised near zero). Exploration: `entropy_coef: 0.0` (Gaussian entropy is unbounded); `init_log_std` and
  `min_log_std` set sigma and its floor.
- Unsupported options raise: `ppo.per_head_clipping: true`, `clip_value`, `per_head_entropy`, `entropy_floor > 0`,
  `entropy_rampup`, `advantage_control_variate`, `ppo.warm_start`, `bc_warmstart.enabled`,
  `action_space.action_cost` / `deviation_cost`, `env.scenario_baseline`.
- GNN: `type: gnn | graph_gnn` both build the sum-aggregation `HEAGNNTrunk` (mean pool default, `pool: max`
  available, always next to a learned attention pool); the trainers log `describe_network_config`, which names keys
  that do nothing. Observation segments that list pumps/valves (speeds, settings, statuses) ride on their edges, and
  the policy head is one shared layer per actuator over its two end junctions and its own observations
  (`graph_spec.edges.actuator_ends`; re-export an older graph spec). Both trainers copy `graph_spec.json` into the run
  dir and stamp `graph_spec_hash`; `eval_policy.py` rebuilds the GNN from that copy. An edge index outside the node
  set raises. No config trains the GNN yet: the GNN has no run against the MLP.
- The continuous trainer's greedy probe (`checkpoint.probe_scenarios`, default 12 deduplicated train scenarios, rescuable
  deaths first) runs against a do-nothing reference measured at run start (`probe_reference.json`) and logs
  `probe_ddeficit_vs_dn_m`, `probe_survival_delta`, `probe_delta_vs_dn`. It is a collapse tripwire, not a selector, and
  can rank checkpoints backwards; select on the paired evaluation over a checkpoint shortlist. The training curve also
  mis-ranks checkpoints; read `episode_return_mean` (undiscounted), never `return_mean` (discounted).
- `--seed` passes through `apply_seed_override` before hashing: it sets `seed` and `collection.scenario_seed` (replacing
  a pinned value, logged) and suffixes the run name `_s<seed>`.
- `train_hash` hashes the resolved config: file paths, never their bytes, and no code. A model, corpus or labels file
  rewritten in place leaves the run skip-eligible. `find_completed_run` checks the base dir
  and its numeric forks; `resolve_run_dir` forks to `<name>_1` when the base exists. `--force` re-trains;
  `purge_run_dir` deletes `checkpoints/.run_hash`. A crash
  writes no `final.pkl` and no `.run_hash`; Ctrl-C writes `final.pkl` without marking done; `env.close()` always runs.
  Judge a run by `logs/metrics.jsonl`, never by exit code and `final.pkl`. Neither trainer resumes: a re-run starts
  from scratch.
- `training_provenance` (design fingerprint, model and corpus paths, `<split>_corpus_hash`) goes into
  `run_spec.contracts` and every checkpoint. `train_scenarios_hash` hashes the oversampled slot list: compare corpora
  on `*_corpus_hash` only. A tool that measures a design loads the live config; a `run_spec.json` replays one run.

## 6. Evaluation

- The comparison of record is the trained policy against do-nothing (design setpoints held), paired by scenario id.
  Static postures, `max_pumps_valves` and oracles are diagnostics showing a prize exists; never table them as the bar.
- `eval_baselines.py --config <cfg> --output-dir <dir>` runs `do_nothing` and `max_pumps_valves` on every scenario. The
  default `runs/<net>/baselines_md/` is overwritten in place: give each reward generation its own dir and pass
  `--baseline <dir>/baseline_results_md_full.json` explicitly. Measure the bar under the policy's env: `h1_bar.yaml`
  (env_hinge).
- `eval_policy.py --run-dir runs/morganfield/<run> --baseline <bar>` replays the run's `run_spec.json` config on every
  scenario (`--scenario-set eval|stress|train`); `--checkpoint step_<N>.pkl` resolves bare names under the run dir and
  writes `eval_md_<set>_<N>.json`.
- `paired_vs_do_nothing` compares `reward_fingerprint` (`<keyset>:<payload>`: a keyset difference means not comparable,
  a payload difference a different reward; the scored junction set enters by content), `design_fingerprint`
  (model bytes), `code_fingerprint` (`eval_stack_files()`:
  `common.py`, `provenance.py`, `paired_stats.py`, `episodes.py`, `eval_policy.py`, `eval_baselines.py`; not `wds/` or
  `rl/`) and
  `scenario_corpus_hash`;
  the eval JSON also carries `provenance_drift`. A mismatch is a warning; an absent stamp is an UNVERIFIED note, never
  a match. The reward fingerprint hashes `REWARD_FINGERPRINT_KEYS` plus the deadband; an absent key stamps as the
  env's default.
- Both evaluators cache on inputs only (eval: run config, checkpoint, baseline bytes, episode count, set), blind
  to code; a cache hit skips the stamp checks. After a code fix re-run with `--force`.
- Baseline solver failures are excluded one-sidedly (failed policy episodes are kept). `endpoints` reports
  `band_deficit_horizon` (dead steps at the cap; positive = better), `band_horizon`, survival by exact McNemar with
  `attainable_p_floor` = 2 x 2^-k (a row at its floor is underpowered, not negative), `zero_violation_days` and
  `band_full_both_survive`. Under the hinge objective these are the headline; the return delta is secondary.
  Survival comes from `termination_reason` (`horizon`), never from episode length; a solver failure counts as
  neither. Survival and band differences need very different n: a sample that settles one may not settle the other.
- Report every sign test with W/L/T, tie fraction and explicit direction under both conventions; the primary is ties as
  losses. A two-sided binomial p is direction-blind. Put the median beside every mean (a positive mean with a losing
  sign test is tail-carried), and per-tier and the do-nothing-outcome strata (`by_do_nothing_outcome`: clean / deficit /
  collapse) beside aggregates.
- Never difference two summaries over shared units (scenarios, seeds): join on the unit and difference per unit. Watch
  for arms each summarised against a common baseline, best-of-A vs worst-of-B, CI overlap and group means over
  matchable seeds. Conversely, check the joined units are the same: ids repeat across corpora, so compare corpus and
  design hashes. Never pool a McNemar test across seeds scored on the same scenarios. Compare arms seed-matched at one
  width; one seed cannot separate an arm effect from seed spread.
- Score every scenario of a split (`--n-episodes` and `--episodes` default to 0 = all). A diagnostic on a selected
  subset (the severest or worst-return deaths) can invert its answer: sample the whole corpus or state the
  conditioning.

## 7. Operational pitfalls

- WNTR's `EpanetSimulator.run_sim()` writes `temp.*` into the working directory, and concurrent solves read each other's
  files: pass a private `file_prefix` in the temp dir, as `scripts/eps.run` does
  (`test_no_run_sim_call_writes_scratch_into_the_working_directory` checks every call site).
- Each `EpanetControlEnv` makes `TEMP/wdsrl_epanet_ctl_<pid>_*`, removed by `close()`; a killed worker leaks its dir:
  after a mass kill, delete dirs older than every live process.
- Run the data scripts with `PYTHONIOENCODING=utf-8 PYTHONUTF8=1` (they print non-ASCII and die under a redirected
  cp1252 stdout).
- A helper that swallows solver exceptions must never return values a success test accepts (`held == n_steps` holds at
  0 == 0): check that steps were solved.
- Another installed checkout can shadow `scripts` and `wds` outside the repo root. Scripts pin the repo root first on
  `sys.path`; ad-hoc code must do the same or run from the root.
- Catalog `values` pad hold slots with NaN, and min()/max() over NaN silently picks HOLD: posture tools filter NaN and
  run a settings-readback probe.
- In Git Bash `pgrep` does not see Windows processes, and a `nohup ... &` launched from a tool call is reaped. Use the
  tool's background mechanism or a completion sentinel, give long loops a heartbeat file, and after a kill confirm the
  worker and its parent loop are both gone. A check for an output file cannot tell a dead process from a slow one.
- Some tests assert on source text (`inspect.getsource` in `test_structural_fixes.py`, `test_scenario_corpus_pin.py`)
  and break on renames. `test_scenario_corpus_pin.py` globs every config at collection, so a config deleted mid-run
  fails it; re-run before diagnosing.

## 8. Entry points

| task | command |
|---|---|
| MD catalog | `python scripts/data/build_catalog.py` |
| Continuous spec | `python scripts/data/build_continuous_spec.py [-n morganfield]` |
| Graph spec | `python scripts/data/export_graph_spec.py --inp data/networks/morganfield/morganfield.inp --obs-map data/networks/morganfield/specs/observation_map.json` |
| Scenario corpus | `python scripts/data/generate_scenarios.py --config data/networks/morganfield/scenario_config.yaml` |
| Sampling labels | `python scripts/data/compute_scenario_baselines.py --network morganfield` (severity comes with the corpus) |
| Checks | `python scripts/validation/validate_reward_config.py --config <cfg>`, `python scripts/validation/convergence_stress_test.py --config <cfg> --n 300` |
| Train | `python scripts/train_ppo.py --config <md or cont cfg> --num-envs 12 --seed <s>` (`action_space.type` picks the track) |
| Do-nothing bar | `python scripts/eval_baselines.py --config data/networks/morganfield/configs/h1_bar.yaml --output-dir <dir>` |
| Evaluate | `python scripts/eval_policy.py --run-dir runs/morganfield/<run> --baseline <bar> [--checkpoint step_<N>.pkl] [--force]` |
| Diagnostics | optimiser health `python scripts/analysis/run_health.py --run-glob "runs/morganfield/*"` |
| Figures | `figures/fig1/make_fig1a.py`; `figures/anim/make_zoned_animation.py` (the circular-corpus figure fig3 and its fig2/fig_panel cache were removed with that corpus) |

Tests: `python -m pytest -q` from the repo root with the `wdsrl` conda python (`pyproject.toml` sets `pythonpath = ["."]`);
`-m "not slow"` skips the training and eval smoke runs.
