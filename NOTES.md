# wdn-fireflow-drl: project notes

Deep reinforcement learning control of Kentucky water distribution networks under wildfire fire-flow demand.
EPANET, driven through WNTR's toolkit, simulates an episode of `horizon_steps` control steps of `dt_minutes`
each (the scenario corpus sets both); a PPO agent (JAX/Flax) commands the pump speeds and PRV setpoints of a pump + PRV design,
one catalog level per actuator per step, and is scored against the do-nothing operation of that design on a
fixed corpus of generated fire scenarios. Code: `wds/` (environment, scenario specs), `rl/` (PPO, networks), `scripts/` (data pipeline, training, evaluation), `figures/`, `tests/`.
Data lives under `data/` (the repo ships no network); the trainer writes to `runs/<net>/` and create it when missing.

## 1. Scope and network paths

- The repo ships no network. A network `<net>` is `data/networks/<net>/` (`<net>.inp`, `scenario_config.yaml`,
  `configs/`, `specs/`, `scenarios/`, `landscape/`, optionally `actuator_spec.yaml`); `templates/` holds the two
  configs to copy. `network_name_from_inp`/`_from_config` take its name from the `.inp` stem.
- `resolve_scenario_path` derives the corpus from the config's own `env.inp_path` and raises when an explicit
  `scenarios.<split>_path` names another network; `resolve_labels_path` does the same for `labels_path`. Route every
  corpus and label read through them. `wds.envs.catalog.POSTURE_DELTA_M` is one shift for every network.

## 2. Network model and data

- Inputs. The input format is being redone for the rebuilt networks; until it is settled, a network is what the code
  reads today:
  - `<net>.inp`, the one model file, the actuated design that the env, catalog builders and scenario generator read.
    Nothing in this repo strips actuators from a model or rebuilds one. Demand is fixed data in it (base demands and
    their patterns); nothing here regenerates it, and changing it makes a new model and stales every bar, label and
    run. The env runs it at the corpus's `dt_minutes` for `horizon_steps`, overwrites its duration, time steps and
    PDA options, removes its simple `[CONTROLS]`, and takes every pump and every PRV as an actuator, in file order. It
    refuses `[RULES]` and pump speed patterns, which would override the agent, a junction with several demand
    categories, of which EPANET hands out one, and a `START CLOCKTIME` other than midnight, from which the fire's
    hours and the agent's clock count. Fire leaks need
    `[OPTIONS] EMITTER EXPONENT 0.5`: EPANET applies one exponent to every emitter, so the env refuses another once a
    leak starts.
  - `scenario_config.yaml` and `configs/<run>.yaml`, copied from `templates/` and filled in.
  - `specs/customer_junctions*.json`, the scored junction set the config names (`env.customer_junctions_path`),
    written by hand; a name the model lacks, or an empty list, is refused. The observation map and the GNN graph
    are built from the `.inp` when a run starts (`wds.envs.env.build_observation_map`, `wds.graph_spec`).
  - Optionally `actuator_spec.yaml` (`actuators[].id`, `type`, `role`): `build_catalog.py` drops a PRV whose role
    contains `isolat`.
- Still to come with the rebuilt networks: which pumps and PRVs are controllable and their safe ranges, the consumer
  set, the time base, and the starting state.
- Tanks start full: the env accepts only `initial_tank_mode: full` (`tests/test_tanks_start_full.py`). Storage stress must come from the scenarios.
- Band [25, 55] m (`service_pressure_min_m`, `service_pressure_max_m`); PDA always, with
  `pda_required_pressure 25.0`, `pda_minimum_pressure 0.1`, `pda_pressure_exponent 0.5` (env defaults match; the
  config sets all three), so the floor is delivery physics as well as scoring.
- Fire sites are every junction except the ends of pump and PRV links, found from the links
  (`wds.fire.chain.hydrant_junctions`), not from ID prefixes.
- The scored set is the customer file the training config names (`env.customer_junctions_path`); it is also the GNN
  graph's `is_customer` node feature, and nothing in the code tests junction names. On the old network it was every
  `J-*` junction: the rest were pump and valve flanges and split nodes, whose demand is a reallocation artifact, not
  service, and an elevation test did not separate them. Termination excludes pump/valve I/O nodes.
- The actuator design is produced outside this repo; nothing here places, sizes or re-verifies one.
- Pump curves are `H(Q) = H0 (1 - (Q/Qr)^2)`, H0 the shutoff head, Qr = 2 x the RATED duty `design_flow_lps`;
  `measured_peak_flow_lps` is diagnostic. Never derive a curve from achieved flow (a weaker pump achieves less, which
  weakens the next curve). Movable settings may be fire-blind; fixed hardware (valve diameters) must pass fire flow.
  A passively fire-resilient design leaves no control problem. A device idle on the design day can carry fire flow.
  Detect a dead pump by flow, never by status (a pump at shutoff head reads OPEN with |Q| ~ 1e-8).
- After a design change, in order, with `PYTHONIOENCODING=utf-8 PYTHONUTF8=1`: edit `specs/customer_junctions*.json`
  by hand if the junction set changed (no script writes it now; the removed onboarding script is in git history);
  `build_catalog.py <training config>` (model, clock and output path are the config's); a new corpus if the junction set or coordinates moved, then
  `compute_scenario_baselines.py` if a config sets `scenarios.sampling`; new bars. Every bar, label, checkpoint and
  figure from the previous design is stale. The commands are in §8.

## 3. Fire scenarios

- One fire model, the impact chain (`wds/fire/chain.py`); the circular front and its
  corpus were removed on 2026-12-07 (in git history before that). Parameters live in `fire.chain`, each marked SOURCED
  or ASSUMPTION in `data/networks/<net>/scenario_config.yaml`, the only copy.
- Hazard: minimum travel time on 40 m pixels (`cell_m`; `wds/fire/landscape.py`), each the most common fuel of its 10 m
  pixels: WorldCover land cover burning as the nearest LANDFIRE fuel model of its family, with LANDFIRE terrain; every
  Microsoft building footprint is a node of the graph. Vegetation spreads at
  Behave's Rothermel rate (`wds/fire/surface.py` matches compiled Behave to 1e-9); a building catches from the front
  with `structure_loss_prob` and lights buildings within 30 m by Hamada; each crop field burns as the CDL's crop leaves
  it (corn GR2, soybeans GR1, winter wheat not at all). The wind changes hourly, following a real fire-season record
  at an ASOS station (`fire.chain.wind`, in the network's time zone `tz`); the front grows hour by hour from where it stood. The tier is drawn first (`tier_distribution` 0.5 /
  0.35 / 0.15) and is the day's fire-danger class (moisture D3L3 / D2L2 / D1L1, 20-ft wind 1-4 / 4-8 / 8-12 m/s), not
  a size. The ignition is uniform in the consumer box + 2 km, town included, among the pixels whose fire reaches a
  junction in time (the ellipse's conditioning: one reverse run at each step's fastest hour, then a forward check).
- Exposure and damage: a junction serves its base-demand share of the system's connections (`service_connections`,
  from EPA SDWIS); its services lie along the nearer half of each pipe it ends (demand is allocated by length); each is lost when the building with the nearest centroid within 30 m burns, or, with no building that near, with `structure_loss_prob` (0.1, unsourced) when the front reaches its spot. A lost
  service is a meter-limited emitter (20 gpm at 15 psi) until isolated and stops consuming domestic demand. Pumps lose
  power from the front's first contact with the 100 m disk around them (exact, not sampled). Buried mains are not damaged. `[COORDINATES]` are feet (x 0.3048).
- Response: engines draw the ISO needed fire flow (500 gpm = 31.5451 L/s) in fire-arrival order, at most `n_engines`
  sites at once (3-12, drawn per scenario), after an 8-14 min response, 1-3 h per site. A site whose structures burned
  out before an engine was free is skipped, so no engine starts more than 2 h after the front. The per-step profile `per_step_requested_lps` is authoritative:
  an unscripted step has no fire, although every burst carries `t_end_step` = `horizon_steps`.
- `fire.impacts` (leaks, pumps) is applied by the env each step between the action and the solve
  (`EpanetControlEnv._apply_impacts`); a de-powered pump's command is held in `catalog.write_setting` and restored.
  EPANET 2.2 keeps reporting a zeroed emitter's last flow in `EN.DEMAND`, so isolation writes a 1e-9 coefficient and
  resets restore emitters before `ENinitH`.
- The env divides injected fire by the demand pattern (floored at 0.05, read from `PATTERN START`) and the demand
  multiplier, so EPANET applies the absolute flow. Scenario ids repeat across corpora; only content
  hashes tell corpora apart. They are computed from the content on every load, never read from the file.
- Corpus `data/networks/<net>/scenarios/{train,val,eval,stress}/`: split seed offsets 0 / 30000 / 10000 / 20000 (so at most 10,000 scenarios a split, or two share fires), `episode.horizon_steps`
  steps of `episode.dt_minutes`, from `python scripts/data/generate_scenarios.py --config data/networks/<net>/scenario_config.yaml`. The bytes
  do not depend on the worker count, or on the x86 machine: the generator keeps numpy and OpenBLAS off AVX-512, whose
  rounding can move a fire's burned area. The stress split replaces `fire` keys through `generation.stress_overrides` (top danger class,
  12-16 m/s wind, 8-16 h of growth; damage and response stay at their training values). One-at-a-time sensitivity:
  `scripts/validation/scenario_sensitivity.py`.
- Each split also holds `scenarios.jsonl` and `fire_manifest.csv` (one row per scenario: fire and impact summary).
- `generate_scenarios.py` writes `scenario_severity.json` per split, stamped with the split's `corpus_hash`, and
  `corpus.json` (config hash, library versions, split hashes); readers refuse a severity or `scenario_labels.json` of
  another corpus (`wds.scenarios.library.load_stamped`). Severity holds `peak_draw_lps` (from the per-step profile,
  never the metadata plateau or `t_end_step`) and `conveyance_limited`, a volume certificate: from the first to the last
  fire step, fire + demand (by its pattern, less the homes lost) against full tanks + the pumps' largest flow, no
  hydraulic solve, margin 1.0. It counts only junctions that reservoir water reaches through a head-curve pump: a
  source with a gravity path or a constant-power pump has no bound, so those junctions are never limited. Outside the
  conveyance-limited scenarios a collapse fails on head, not volume; and since the env terminates on negative pressure,
  never on unmet fire demand, unservable is not unsurvivable.
- Never label infeasibility with an "open every valve, pumps at max" posture (opening raises friction through shared
  mains and drains storage), and never filter training scenarios on `rescuable`, which a posture defines.
- `scenario_labels.json` (`compute_scenario_baselines.py`) must be computed for the corpus
  before any config that reads it is trained.

## 4. Environment and reward

`wds.envs.env.make_env(cfg)` builds `WDSEnv` (Gymnasium; `env.core` is `EpanetControlEnv`) and refuses an env key
that is neither consumed there nor an `EpanetControlEnv.__init__` parameter, so a removed knob cannot run silently as
its default. `VectorEnv` runs one env per subprocess without autoreset. The core's `step()` takes no action: `WDSEnv`
writes settings through `catalog.write_setting` first.

The env block lives in the training config (`templates/train.yaml`). The previous network's config had hinge weight
1.0, clip 30, charge 25, every `J-*` scored, `solver_failure_is_truncation` and obs norm on.

- The objective is collapse avoidance by keeping pressures in band; fire is the disturbance. The hinge pays exactly that:
  `r = -w_b * sum_j w_j h(p_j) / sum_j w_j`, `h(p) = min(cap, max(0, 25 - p)) + min(cap, max(0, p - 55))`,
  `w_j` = base + fire demand at the step, without the homes already burned (floor 0.01 L/s), cap 25 m. It is zero iff every scored junction is in band,
  so the design at a = 0 is the quiet-day argmax; fire enters through the weights. `band_fraction` and the fire
  delivery ratio are reported, never paid.
- Absorbing charge: live raw reward is clipped to +-`step_penalty_clip` (default 30) and every early termination pays
  `absorbing_charge_per_step` (default: the clip) `x max(1, H - step)` once, H the scenario's own `horizon_steps`.
  `_assert_absorbing_dominance` raises unless the charge is at least `min(clip, w_b x hinge_cap_m)`. `WDSEnv` applies `reward_scale` (0.1).
- Return units are set by `reward_scale`, weight, cap, scored set, clip, charge C, horizon H (a death costs
  C x (H - L)), the env flags and the PDA parameters. Change any and re-measure the bar;
  never convert. A truncated-horizon corpus keeps its parent's ids and is a different unit. A rate conditioned on
  survival (fire delivery ratio) favours the arm that dies soonest: report the fire-step count beside it.
- Observation, built from the model (`wds.envs.env.build_observation_map`), in order: `junction_service` (m),
  `tank_levels`, `tank_level_deltas`, `time_features`, `pump_speeds`, `pump_status`, `valve_settings`, `valve_status`,
  `junction_fire_request` (L/s). A run saves its map; evaluation uses that copy.
- `validate_observation_contract` raises at the first reset when a run's saved map does not match the model it is
  evaluated on (fill sites truncate silently): a run trained before the model changed cannot be evaluated on it.
- Only `valve_settings` is scaled at source (clipped, `PRV_SETPOINT_RANGE_M` (2, 60), the levels' own range). Opt-in `env.observation_norm.enabled`
  (on in the previous network's config) maps each segment through `OBS_SEGMENT_RANGES` (`junction_service` (-5, 55): 25 m -> 0,
  55 m -> 1) and clips; it changes the MDP and is stamped as `observation_norm_fingerprint` (`"none"` when off).
- Action: one categorical head per actuator over its catalog levels; level 0 holds the current setting. The levels are
  discrete by choice: every level can be screened before deployment, the rate limit is a mask the policy sees, and a
  2.5 m ladder does not reward setpoint precision a PRV cannot hold.
- MD catalog: `specs/multi_discrete/` (pumps 0.85-1.0 by 0.05; PRVs a uniform 2.5 m ladder over design +-20 m, every
  gap within `valve_max_delta` 2.6), clipped to [2, 60] m. It drops isolators and open-by-design valves (above 60 m);
  PRVs are the only valves.
- After any catalog rebuild run the viability screen (each level alone from the design, one step, no fire; termination
  or min service pressure < 10 m prunes it; the design setpoint is never pruned) and a rate-limit reachability BFS,
  and read them together per head: a head is dead with at most one REACHABLE level. `build_catalog.py` does both.
- `info["action_mask"]` is advisory: the policy enforces it, baselines bypass it, hold (index 0) is always valid. The
  dwell gate is skipped whenever `service_min_pressure_m < emergency_bypass_head_m`, whatever
  `emergency_delta_multiplier` says; the previous network's config set 25.0. Dwell is no realism guarantee during a collapse.
- `wds.envs.catalog.write_setting` gives a PRV `EN_SETTING` only (`STATUS=OPEN` stops it regulating) and a pump STATUS
  before SETTING. The model is in GPM units: toolkit values convert to SI exactly once; WNTR writes convert themselves.
- A solver failure (`pda_failure`) is a toolkit error or EPANET warning 1, an unbalanced solve, which WNTR does not
  raise. It outranks the pressure gates, since the pressures it leaves are not a collapse. Any other toolkit call that
  fails raises and stops the run.
- `terminated` = `pressure_invalid`, `pda_failure` or `terminate_below_m` (0 m); `truncated` = the horizon,
  or a solver failure under `solver_failure_is_truncation` (no charge). The trainer folds truncated into done and GAE
  zeroes the bootstrap there. With `ppo.bootstrap_truncation: true` the trainer adds `gamma * V(final_obs)`
  only on `info["solver_failure_truncated"]` rows, never on the horizon (the day ends; the clock is observed). It
  refuses the env flag without the bootstrap. Under a reward bounded above,
  an uncharged and unbootstrapped exit makes ending the episode optimal.
- `ppo.reward_clip` (default 10.0, null disables) clips return-normalised live rows only; terminal rows enter the buffer
  at full size (`metrics.jsonl`: `reward_clip_live_events`, `reward_clip_terminal_over`).
- Known limitation, the step counter is not the clock: `ENnextH` stops at intermediate tank events, so a step can
  advance less than `dt_minutes` and the last step lands before the horizon; the rate limit is per step. Demand
  patterns are always read at the clock (`_pattern_column`), and the last step is solved like any other. A step spanning
  exactly one interval is not implemented.
- Reset reuse (unchanged model signature): `ENinitH(10)` re-initialises link flows (flag 0 warm-starts from the last
  episode), base demands are restored (fire mutates them), actuators are rewritten, per-episode state is cleared, and
  the status report is off via `EN_setstatusreport` on the project handle. Hold-only or single-episode reuse tests
  cannot expose a leak: drive actuators off-hold and replay a multi-episode sequence against fresh single episodes.

## 5. Training

- The objective is the mean discounted return over the train fires: PPO (Schulman et al. 2017) with GAE (Schulman et al.
  2016) and masked categorical heads (Huang & Ontañón 2022), independent given the observation.
- Collapse never pays: the one-off charge covers the worst live step for every step left, so at any `gamma <= 1` it costs
  at least the worst survival, and about 3 times as much at 0.99 over 288 steps.
- The end of the day is terminal, with no value added, because the clock input shows how much is left (Pardo et al.
  2018). That clock repeats after 24 h, so a longer scenario is refused.
- Holds only approximately: the agent sees neither leaks, lost homes, pump power nor the coming fire, and has no memory;
  training discounts (1/e after about 8 h at 0.99 and 5-minute steps) and the evaluation does not.
- `python scripts/train_ppo.py --config data/networks/<net>/configs/<run>.yaml --num-envs 12 --seed <s>`.
  `--config` is required. For concurrent runs set
  `OMP_NUM_THREADS=2` and `XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"`; stagger them.
- `--num-envs` and `--max-env-steps` fold into the hashed config and the run's `config.yaml`, not the source YAML: read
  width and budget from the run dir. Batch width is a hyperparameter: `num_envs` must be a number, and seeds are never
  pooled across widths.
- Configs with `scenarios.sampling.labels_path` need `scenarios/train/scenario_labels.json`, which is not in the tree:
  run `compute_scenario_baselines.py --config <run config>` first (the trainer raises without it, and on a missing train
  corpus). That script scores do-nothing under the config it is given and a -5 m posture, and stamps
  what decides survival (`provenance.label_stamp`: model, scored junctions, catalog, collapse rule): the trainer refuses
  labels made under another. `scenarios.sampling`
  also takes `oversample` (`rescuable`, the default, or `died`), `tier_exclude` and
  `exclude_conveyance_limited` (default off; set it explicitly so it enters `train_hash`). The scenario cursor is a shuffled
  sweep reseeded per pass (`collection.scenario_shuffle: false` keeps file order).
- The trainer refuses any config key nothing reads (`check_config`; `make_env` for `env`): misspelled, retired or in
  the wrong block, such as `ppo.gamma` (it lives under `learner`). It also refuses a block written twice, a quoted
  `"false"` and an unknown `lr_schedule` or `oversample`. `templates/train.yaml` lists every key.
- GNN: `type: gnn | graph_gnn` both build the sum-aggregation `GNNTrunk` (mean pool default, `pool: max`
  available, always next to a learned attention pool); the trainer logs `describe_network_config`. Observation segments that list pumps/valves (speeds, settings, statuses) ride on their edges, and
  the policy head is one shared layer per actuator over its two end junctions and its own observations
  (`graph_spec.edges.actuator_ends`). The graph is built from the model in SI units (`wds.graph_spec`); the trainer
  saves it as `graph_spec.json` in the run dir and stamps `graph_spec_hash`; `eval_policy.py` rebuilds the GNN from
  that copy. An edge index outside the node set raises.
- `lr_schedule` follows env steps, set once per rollout, so it ends with `max_env_steps` even when `target_kl` skips
  updates.
- The training curve mis-ranks checkpoints: `select_checkpoint.py` picks the lowest mean band deficit on
  the `val` split, never on `eval`: the best of several noisy scores is biased high, so `eval` is run once, on the chosen
  checkpoint. The choice needs no baseline; for a verdict on `val`, measure its own bar first (`eval_baselines.py
  --scenarios-path .../scenarios/val/scenarios.jsonl --output-dir runs/<net>/baselines_val`). Read
  `episode_return_mean` (undiscounted), never `return_mean` (discounted).
- `--seed` passes through `apply_seed_override` before hashing: it sets `seed` and `collection.scenario_seed` (replacing
  a pinned value, logged) and suffixes the run name `_s<seed>`.
- `train_hash` hashes the resolved config and the bytes of the model, scored junctions, train corpus, catalog and labels
  (`compute_input_hash`), and no code. `find_completed_run` checks the base dir
  and its numeric forks; `resolve_run_dir` forks to `<name>_1` when the base exists. `--force` re-trains. A crash
  writes no `final.pkl` and no `.run_hash`; Ctrl-C writes `final.pkl` without marking done; `env.close()` always runs.
  Judge a run by `logs/metrics.jsonl`, never by exit code and `final.pkl`. The trainer does not resume: a re-run starts
  from scratch.
- `run_spec.code` holds the git commit and whether `rl/`, `scripts/` or `wds/` differed from it (None outside a checkout).
- `training_provenance` (design fingerprint, model and corpus paths, `<split>_corpus_hash`) goes into
  `run_spec.contracts` and every checkpoint. `train_scenarios_hash` hashes the oversampled slot list: compare corpora
  on `*_corpus_hash` only. A tool that measures a design loads the live config; a `run_spec.json` replays one run.

## 6. Evaluation

- The comparison of record is the trained policy against do-nothing (design setpoints held), paired by scenario id. Beside
  it stands `static_posture` (pumps at top speed, PRVs 5 m below design, written once): a policy that beats do-nothing but
  not the posture has not shown that learning was needed. The baselines ignore the rate limit, which favours them.
  `max_pumps_valves` and oracles are diagnostics; never table them as the bar.
- Report an arm over several seeds: `scripts/analysis/seed_summary.py` takes one eval file per seed and gives the mean and a
  t-interval over seeds against both baselines. It refuses a run that did not finish training (`training_finished` in the eval
  file: the run has `checkpoints/.run_hash`).
- `eval_baselines.py --config <cfg> --output-dir <dir>` runs all three baselines on every scenario. The
  default `runs/<net>/baselines_md/` is overwritten in place: give each reward generation its own dir and pass
  `--baseline <dir>/baseline_results_md_full.json` explicitly. Measure the bar under the policy's own
  config.
- `eval_policy.py --run-dir runs/<net>/<run> --baseline <bar>` replays the run's `run_spec.json` config on every
  scenario (`--scenario-set val|eval|stress|train`); `--checkpoint step_<N>.pkl` resolves bare names under the run dir and
  writes `eval_md_<set>_<N>.json`. Days are played in parallel (`--num-workers`), the network on the CPU.
- `load_baseline` compares `reward_fingerprint` (`<keyset>:<payload>`: a keyset difference means not comparable,
  a payload difference a different reward; the scored junction set enters by content), `design_fingerprint`
  (model bytes), `code_fingerprint` (`eval_stack_files()`:
  `common.py`, `provenance.py`, `paired_stats.py`, `episodes.py`, `eval_policy.py`, `eval_baselines.py` and `wds/envs/`,
  not `rl/`) and `scenario_corpus_hash`;
  the eval JSON also carries `provenance_drift` (the model and the split it scored). A mismatch is a warning; an absent stamp is an UNVERIFIED note, never
  a match. The reward fingerprint hashes `REWARD_FINGERPRINT_KEYS` and the scored set; an absent key stamps as the
  env's default.
- Both evaluators cache on inputs only (config, model, corpus, episode count; eval also checkpoint, baseline and set;
  files by content), blind to code; a cache hit skips the stamp checks. After a code fix re-run with `--force`.
- Baseline solver failures are excluded one-sidedly (failed policy episodes are kept). `endpoints` reports
  `band_deficit_horizon` (dead steps at the cap; positive = better), `band_horizon`, survival by exact McNemar with
  `attainable_p_floor` = 2 x 2^-k (a row at its floor is underpowered, not negative), `zero_violation_days` and
  `band_full_both_survive`. The verdict is read on `band_deficit_horizon` everywhere (`paired_stats.headline`,
  `verdict_line`), never on the return: with `solver_failure_is_truncation` a crashed day ends uncharged and scores well.
  Survival comes from `termination_reason` (`horizon`), never from episode length; a solver failure counts as
  neither. Survival and band differences need very different n: a sample that settles one may not settle the other.
- Report every sign test with W/L/T, tie fraction and explicit direction. Ties are left out of the test: the best
  policy ties on every day do-nothing already keeps in band (161 of 300 eval days on the old network), so counting
  ties as losses calls a policy that never loses worse. A two-sided binomial p is direction-blind. Put the median beside every mean (a positive mean with a losing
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
  files: pass a private `file_prefix` in the temp dir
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
| MD catalog | `python scripts/data/build_catalog.py <cfg>` |
| Scenario corpus | `python scripts/data/generate_scenarios.py --config data/networks/<net>/scenario_config.yaml` |
| Sampling labels (optional) | `python scripts/data/compute_scenario_baselines.py --config <cfg>`, only for a config that sets `scenarios.sampling` (severity comes with the corpus) |
| Checks | `python scripts/validation/convergence_stress_test.py --config <cfg> --n 300` (exits 1 on FAIL; the env checks the reward settings when it is built) |
| Train | `python scripts/train_ppo.py --config <cfg> --num-envs 12 --seed <s>` |
| Do-nothing bar | `python scripts/eval_baselines.py --config <cfg> --output-dir <dir>` |
| Choose a checkpoint | `python scripts/select_checkpoint.py --run-dir runs/<net>/<run>` |
| Evaluate | `python scripts/eval_policy.py --run-dir runs/<net>/<run> --baseline <bar> [--checkpoint step_<N>.pkl] [--force]` |
| Across seeds | `python scripts/analysis/seed_summary.py runs/<net>/<arm>_s*/eval_md_eval_<step>.json` |
| Diagnostics | optimiser health `python scripts/analysis/run_health.py --run-glob "runs/<net>/*"` |
| Corpus browser | `python figures/fire_dashboard/make_dashboard.py --config data/networks/<net>/scenario_config.yaml` |

Tests: `python -m pytest -q` from the repo root with the `wdsrl` conda python (`pyproject.toml` sets `pythonpath = ["."]`).
