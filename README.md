# wdn-fireflow-drl

Deep reinforcement learning control of a Kentucky water distribution network under
wildfire fire-flow demand. A PPO agent sets pump speeds and pressure-reducing-valve (PRV)
setpoints on an EPANET model over a 288-step day (one step per EPANET hydraulic step,
nominally 5 minutes and shorter when a tank event falls inside it) while a wildfire draws
fire flow from hydrants. The objective is to avoid pressure collapse while keeping customer
pressures inside the 25-55 m service band.

The package holds the network model and its synthetic demand, a fire-scenario generator,
a Gymnasium environment around the EPANET toolkit, JAX/Flax PPO trainers for a
multi-discrete and a continuous action track, evaluation and baseline tools, and figure
scripts. Project rules and conventions are in [NOTES.md](NOTES.md).

## Pipeline

```mermaid
flowchart LR
    subgraph P1["Data preparation"]
        direction TB
        s1["<b>1. Network model</b><br/>WDSRD model with<br/>5 pumps, 7 PRVs,<br/>synthetic demand<br/><code>morganfield.inp</code>"]
        s2["<b>2. Fire scenarios</b><br/>5000 train · 300 eval<br/>50 stress<br/><code>generate_scenarios.py</code>"]
        s3["<b>3. Config check</b><br/><code>validate_reward_config.py</code>"]
        s1 --> s2 --> s3
    end
    subgraph P2["Learning"]
        direction TB
        s4["<b>4. Train PPO agent</b><br/>pump speeds and<br/>PRV setpoints<br/>over a 288-step day<br/><code>train_ppo.py</code>"]
        s5["<b>5. Baseline</b><br/>design setpoints<br/>held (do-nothing)<br/><code>eval_baselines.py</code>"]
        s4 ~~~ s5
    end
    subgraph P3["Results"]
        direction TB
        s6["<b>6. Evaluation</b><br/>agent vs baseline<br/>on each scenario<br/><code>eval_policy.py</code>"]
        s7["<b>7. Figures</b><br/><code>figures/</code>"]
        s6 --> s7
    end
    P1 --> P2 --> P3
```

Commands for each step are in [Quick start](#quick-start).

## Network

| name | utility | PWSID | town, county | WDSRD id | demand-realisation id |
|---|---|---|---|---|---|
| `morganfield` | Morganfield Water Works | `KY1130293` | Morganfield, Union County, KY | `ky3` | `Network-KY3` |

The model comes from the Water Distribution System Research Database (WDSRD); the town
identification comes from the `salhab_netmatch` matching of WDSRD models to KyGIS water
lines. `scripts.common.NETWORKS` is a closed set holding only `morganfield`, and every
config-resolution path rejects any other network name.

- `data/networks/morganfield/morganfield.inp`: the actuated model the environment runs,
  with its synthetic demand written in. Its 12 actuators are described in
  `actuator_spec.yaml` beside it: 5 pumps and 7 PRVs, two of which (`PRV_P-341` and
  `PRV_P-342`) are isolators held closed outside the action space. The spec's `verified:`
  block records the band check over the 24 h cycle. Episodes start with the tanks full.
  The actuator design is produced outside this repository (see *Replacing the actuator
  design*).

Only the 259 consumer junctions (`J-*`) are scored and can burn; the other junctions of
the actuated model are pump flanges (`I-Pump-*`) and the split nodes each actuator sits
between (`MA_*`, `MB_*`).

## Demand

The demand is fixed data: base demands and one 288-point, 5-minute pattern per junction,
written into `data/networks/morganfield/morganfield.inp`. It is one realisation of the
synthetic generator of the sibling research repository `salhab_tunable` (`cl_wdn`, keyed
to `Network-KY3`, seed 0). The generator is a top-down cyclostationary NORTA model
(Kossieris et al. 2019) with skewed-Gaussian category shapes of SIMDEUM lineage, per-node
phase jitter, log-normal AR(1) noise and a CV aggregation scaling law. Base demand is
reallocated by pipe length over every junction, keeping the system total. The categories
(residential, commercial, industrial) come from `data/fireflow/classes_morganfield.json`;
the pump flanges are classed as residential. This repository does not regenerate the
demand.

## Fire scenarios

`scripts/data/generate_scenarios.py` reads `data/networks/morganfield/scenario_config.yaml`,
where every parameter is marked SOURCED or ASSUMPTION. Each scenario is one fire through
an impact chain (`wds/fire/`, `docs/fire_impact_chain.md`):

- hazard: Behave surface spread (Rothermel, Scott & Burgan fuels) by minimum travel time
  over the real ground, crops and buildings, under the hourly wind of a real day from a
  fire-season record. The fire runs on 40 m pixels of land cover, fuels, crops and
  terrain, with every building footprint a node, and passes from building to building by
  Hamada (`wds/fire/landscape.py`). Tiers 1 / 2 / 3, drawn with probability
  0.50 / 0.35 / 0.15, are the day's fire-danger class (moisture and wind), not fire size.
- exposure and damage: services along each junction's pipe catchment are exposed as the
  front passes. When a structure is lost, it stops consuming water and leaks, at a rate
  limited by its meter, until crews isolate it. Pumps lose power near the front.
- response: engines draw the ISO needed fire flow (31.5451 L/s = 500 US gpm) at reached
  consumer junctions, at most `n_engines` at once, drawn per scenario from 3 to 12
  (local department up to mutual aid), skipping sites already burned out. Ignitions fall
  anywhere in the day.
- environment: the per-step profile (`per_step_requested_lps`) sets each step's fire
  draw, and a step the profile doesn't list has no fire, even though every burst carries
  `t_end_step: 288`. The env applies `fire.impacts` (leaks, pump outages) every step.

`data/networks/morganfield/scenarios/{train,eval,stress}/` holds 5000 / 300 / 50
scenarios (seed 42): `scenarios.jsonl`, `fire_manifest.csv` (one row per scenario, fire and
impact summary) and `scenario_severity.json` (tier, peak draw and a volume-feasibility
certificate per scenario, stamped with the split's `corpus_hash`), plus `corpus.json` (config
hash, library versions, split hashes). Training and evaluation refuse a severity or label
file computed from another corpus. The stress
split is a worse fire day than any in training (`generation.stress_overrides`: top danger
class, 12-16 m/s wind, 8-16 h of growth); do-nothing collapses on 27 of its 50 scenarios
(54%) against 69 of the 300 eval ones (23%). `docs/fire_impact_chain.md` brackets every
assumption's effect on that rate (`scripts/validation/scenario_sensitivity.py`). Those
sensitivity runs predate the current hazard model, which produced the shipped corpus
(2026-12-10); `docs/fire_spread_model.md` plans the next engine.

## RL framework

```mermaid
flowchart TB
    SC(["<b>Fire scenario</b>: one day from the train corpus"])

    %% subgraphs are declared bottom-up: Mermaid lays them out in reverse order,
    %% so this keeps the environment on top when the two loops are drawn
    subgraph LEARN["PPO learner · scripts/train_ppo.py"]
        direction LR
        BUF["<b>Rollout buffer</b><br/>12 days × 512 steps"]
        GAE["<b>Advantages</b><br/>GAE"]
        UPD["<b>PPO update</b><br/>clipped objective,<br/>epochs × minibatches"]
        BUF --> GAE --> UPD
    end

    subgraph AGENT["Actor-critic · rl/"]
        direction LR
        TRUNK["<b>Trunk</b><br/>MLP, or GNN<br/>over the pipe graph"]
        ACTOR["<b>Actor</b>, one head<br/>per actuator:<br/>a level (discrete track)<br/>or a position (continuous)"]
        CRITIC["<b>Critic</b><br/>value V(s)"]
        TRUNK --> ACTOR
        TRUNK --> CRITIC
    end

    subgraph ENV["Environment · wds/envs"]
        direction LR
        SIM["<b>EPANET step</b><br/>5 min, up to 288 a day<br/>fire flow, leaks, outages"]
        OBS["<b>Observation s</b><br/>pressures, tank levels,<br/>actuators, time, fire"]
        REW["<b>Reward r</b><br/>minus the demand-<br/>weighted deficit<br/>outside 25-55 m"]
        SIM --> OBS
        SIM --> REW
    end

    EVAL(["<b>Evaluation</b>: 300 eval days, paired with do-nothing"])

    SC --> ENV
    ENV -->|"state s, reward r"| AGENT
    AGENT -->|"action a<br/>every 5 min"| ENV
    AGENT -->|"transitions"| LEARN
    LEARN -->|"new weights<br/>every 512 steps"| AGENT
    LEARN -.->|"checkpoints"| EVAL
```

Two feedback loops run. In the **control loop**, each step the agent reads the state and sets
every actuator it controls; EPANET advances the network 5 minutes under the scenario's fire
demand and returns the next state and the reward. A day ends after 288 steps, or early when
a consumer junction loses pressure (collapse, charged an absorbing penalty for every
remaining step); a solver failure ends it as a truncation, valued by the critic. In the
**learning loop**, twelve days run in parallel, and every 512 steps their transitions feed
one PPO update whose new weights act from the next step on. Checkpoints are evaluated
greedily on the eval split, paired scenario by scenario with the do-nothing baseline.

`wds.envs.env.make_env(cfg)` builds `WDSEnv`, a `gymnasium.Env` around `EpanetControlEnv`
(`wds/envs/epanet_control.py`), which steps the EPANET toolkit through the day. The
observation holds junction pressures, tank levels and their changes, time features,
actuator settings and status, and the per-junction fire request, laid out by the spec
directory's `observation_map.json` and checked against the loaded model at the first reset.

`scripts/train_ppo.py` trains either track; the config's `action_space.type` picks it.

- **Multi-discrete**: one categorical head per commandable
  actuator over a level catalog (`specs/multi_discrete/action_catalog_md.json`, index 0 =
  hold), with a per-actuator rate-limit mask (`wds/envs/mask.py`) in `info["action_mask"]`.
- **Continuous** (`wds/envs/continuous.py`): one action in
  [-1, 1] per actuator, a position relative to the design,
  `target = clip(design + a * scale, lo, hi)`, approached by at most one rate-limit step
  per interval, so `a = 0` holds the design. `specs/continuous/` covers the PRVs only.

Policies use an MLP or a sum-aggregation GNN trunk (`rl/model_factory.py`); with the GNN,
each actuator's head also reads the two junctions it sits between.

The reward (`configs/env_hinge.yaml`) is the negative demand-weighted band deficit in
metres: how far each consumer junction sits outside [25, 55] m, weighted by its base plus
fire demand, under pressure-dependent analysis and on normalised observations. Artifacts
carry reward, design, corpus and code fingerprints, and the paired comparison against
do-nothing warns when they disagree.

## Installation

Python 3.10 or later. The tests and the shipped corpus were produced with Python 3.13 and
the exact versions in `requirements-lock.txt`; install those to reproduce them (CI does, on
every push):

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt && pip install -e . --no-deps
# or, with minimum versions only: pip install -e ".[dev,figures]"
```

Core dependencies: JAX, Flax, Optax, Orbax, Gymnasium, WNTR (which bundles the EPANET
toolkit), NumPy, SciPy, pandas, PyYAML, Matplotlib; the `figures` extra adds svgpath2mpl,
pyproj and pillow. Run every command from the repository root; scripts that import the
repository packages put the root first on `sys.path`, so another installed checkout cannot
shadow `scripts`, `wds` or `rl`. On Windows, set `PYTHONIOENCODING=utf-8 PYTHONUTF8=1` for
the data scripts. When several trainers
share a machine, cap their thread pools with `OMP_NUM_THREADS=2` and
`XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"`.

## Repository layout

```
wds/envs/           env.py (WDSEnv, make_env), epanet_control.py (simulator core) with
                    epanet_toolkit.py, epanet_scenario.py and epanet_scoring.py,
                    continuous.py, catalog.py, mask.py, vector_env.py
wds/paths.py        network pin and config path resolution
wds/scenarios/      scenario specs, JSONL libraries, severity labels
wds/fire/           wildfire impact chain: Behave fuels and surface spread, hazard,
                    exposure, damage and response
rl/                 MLP/GNN actor-critics, PPO losses, rollout buffer and GAE
scripts/            trainers (train_common.py holds what both share), evaluators,
                    paired_stats.py (the paired comparison against do-nothing),
                    provenance.py (fingerprints), runs.py (run cache), common.py
                    (logging, workers, config loading), config loader, EPS helpers
scripts/data/       scenario generation and severity labels, action catalogs and
                    specs, graph spec, per-scenario labels
scripts/validation/ reward-config check, solver stress test
scripts/analysis/   run_health.py: training health and paired eval per run
figures/            fig1/, anim/, common.py, assets/ (actuator glyphs)
data/fireflow/      demand classes (fig1); capacity reference data
data/networks/morganfield/   actuated model, actuator_spec.yaml, scenario_config.yaml
    configs/        env_hinge.yaml (dynamics, reward), h1_* run configs
    specs/          observation map, multi-discrete catalog, graph spec, continuous action spec
    scenarios/      train/, eval/, stress/
docs/, references/  fire-spread model design note; reference papers
tests/              pytest suite
```

Trainers write `runs/morganfield/<run name>/` (`--seed` appends `_s<seed>`), where
`eval_policy.py` adds `eval_md_<set>.json`. Trainers and evaluators skip work whose inputs
are unchanged; `--force` redoes it.

## Quick start

```bash
python scripts/validation/validate_reward_config.py --config data/networks/morganfield/configs/h1_prv_hinge.yaml
python scripts/data/generate_scenarios.py --config data/networks/morganfield/scenario_config.yaml   # + severity, corpus.json
python scripts/data/compute_scenario_baselines.py --network morganfield   # train labels; continuous configs need them

# training, both tracks
python scripts/train_ppo.py --config data/networks/morganfield/configs/h1_bar.yaml --seed 42
python scripts/train_ppo.py --config data/networks/morganfield/configs/h1_prv_hinge.yaml --num-envs 12 --seed 42

# do-nothing bar under the same reward, then a paired evaluation against it
python scripts/eval_baselines.py --config data/networks/morganfield/configs/h1_bar.yaml --output-dir runs/morganfield/baselines_hinge
python scripts/eval_policy.py --run-dir runs/morganfield/morganfield_h1_prv_hinge_s42 \
    --baseline runs/morganfield/baselines_hinge/baseline_results_md_full.json

# figures
python figures/fig1/make_fig1a.py                # -> figures/fig1/fig1a.{png,pdf}
python figures/anim/make_zoned_animation.py      # -> figures/anim/morganfield_cycle.gif

python -m pytest -q                              # add -m "not slow" to skip smoke runs
                                                 # (slow includes the corpus reproduction check)
```

## Replacing the actuator design

A replacement drops in as `data/networks/morganfield/morganfield.inp` plus an
`actuator_spec.yaml` with `isolat` in the role of every isolator and a `verified:` block.
`specs/observation_map.json` and `specs/customer_junctions*.json` are committed; edit them
by hand if the actuator counts or the junction set change (the onboarding script that wrote
them is in git history). Then regenerate, with `PYTHONIOENCODING=utf-8 PYTHONUTF8=1`:

```bash
python scripts/data/export_graph_spec.py --inp data/networks/morganfield/morganfield.inp \
    --obs-map data/networks/morganfield/specs/observation_map.json   # specs/graph_spec.json
python scripts/data/build_catalog.py             # specs/multi_discrete
python scripts/data/build_continuous_spec.py     # specs/continuous
```

Then regenerate the corpus and re-run `compute_scenario_baselines.py` and the
baselines: they belong to the design they measure.

## Acknowledgements

This project builds on the following open-source software:

- **EPANET** for hydraulic simulation: Rossman, L., Woo, H., Tryby, M., Shang, F., Janke, R.,
  Haxton, T. (2020). *EPANET 2.2 User Manual*. U.S. EPA, EPA/600/R-20/133.
- **WNTR**, which loads the network and wraps the EPANET toolkit: Klise, K. A., Bynum, M.,
  Moriarty, D., Murray, R. (2017). A software framework for assessing the resilience of
  drinking water systems to disasters with an example earthquake case study. *Environmental
  Modelling & Software* 95, 420-431. doi:10.1016/j.envsoft.2017.06.022.
- **Gymnasium**, the environment interface. It is the Farama Foundation's maintained successor
  to OpenAI Gym: Towers, M., et al. (2024). Gymnasium: a standard interface for reinforcement
  learning environments. arXiv:2407.17032.
- **JAX**, which runs the policy and PPO computations: Bradbury, J., et al. (2018). JAX: composable
  transformations of Python+NumPy programs. github.com/jax-ml/jax.
- **Flax**, for the networks: Heek, J., et al. Flax: a neural network library and ecosystem for JAX.
  github.com/google/flax.
- **Optax**, for the optimisers: DeepMind et al. (2020). The DeepMind JAX ecosystem.
  github.com/google-deepmind.

The related literature on deep RL for water networks is indexed in `references/README.md`.
