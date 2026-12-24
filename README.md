# wdn-fireflow-drl

Deep reinforcement learning for Kentucky water distribution networks that must supply fire
flow during a wildfire. A PPO agent sets pump speeds and pressure-reducing-valve (PRV)
setpoints on an EPANET model while the fire draws water from hydrants. It decides once per
EPANET hydraulic step, which is shorter when a tank event falls inside it, and an episode is
`horizon_steps` steps long. The aim is to avoid pressure collapse and to keep customer
pressures inside the 25-55 m service band.

The repository has a fire-scenario generator, a Gymnasium environment around the EPANET
toolkit, a JAX/Flax PPO trainer with one discrete action head per actuator, evaluation and
baseline tools, and a scenario browser. [NOTES.md](NOTES.md) holds the project's rules and
conventions.

## Pipeline

```mermaid
flowchart LR
    subgraph P1["Data"]
        direction TB
        s1["<b>Network model</b><br/>pumps, PRVs<br/>demand"]
        s2["<b>Wildfire scenarios</b><br/>train<br/>val<br/>eval<br/>stress"]
        s1 --> s2
    end
    subgraph P2["Learning"]
        direction TB
        s3["<b>Hydraulic model</b><br/>EPANET (PDA)<br/>reward: 25-55 m<br/>pressure band"]
        s4["<b>PPO agent</b><br/>pump speeds<br/>PRV setpoints<br/>every hydraulic step"]
        s3 --> s4
    end
    subgraph P3["Evaluation"]
        s5["<b>Paired comparison</b><br/>agent vs<br/>do-nothing<br/>per scenario"]
    end
    P1 --> P2 --> P3
```

[NOTES.md §8](NOTES.md#8-entry-points) lists the command for each stage, in pipeline order.

## Network

The repository ships no network. The input format is being redone for the rebuilt networks
this project will train on. Until it is settled, a network `<net>` is made of the files the
code reads today ([NOTES.md §2](NOTES.md#2-network-model-and-data) has the build order):

- `data/networks/<net>/<net>.inp`, the model the environment runs, with its demand written
  in. Every pump and every PRV in it is an actuator.
- `scenario_config.yaml` and `configs/<run>.yaml` beside it. Copy them from `templates/` and
  fill them in.
- `specs/customer_junctions*.json`, the scored junction set. You write it by hand, since no
  script does yet. The observation map and the GNN graph are built from the `.inp`.
- `landscape/` (from `fetch_landscape.py`) and `scenarios/` (from `generate_scenarios.py`).
- `actuator_spec.yaml`, which is optional. Catalog builds drop a PRV whose `role` in it
  contains `isolat`.

The environment stops with an error if the model could override the agent or be misread. To
avoid that, `<net>.inp` needs:

- no `[RULES]` and no pump speed patterns (simple `[CONTROLS]` are removed for you);
- one demand category per junction;
- a day that starts at midnight (`START CLOCKTIME`);
- `EMITTER EXPONENT 0.5`, if any fire causes leaks.

Episodes start with the tanks full. The actuator design is produced outside this repository.

Only the junctions named in `specs/customer_junctions*.json` are scored. A junction's name has
no effect. A fire can be placed at any junction except the ends of pump and PRV links.

## Demand

Demand is fixed data: base demands and their patterns, written into
`data/networks/<net>/<net>.inp`. Nothing in this repository generates it.

## Fire scenarios

`scripts/data/generate_scenarios.py` reads `data/networks/<net>/scenario_config.yaml`, your
copy of the one in `templates/`. The values below are the template's. Those it marks "per
network" were set for a network no longer in use, so check them for yours.

Each scenario is one fire followed through an impact chain (`wds/fire/`):

- Hazard: the fire spreads at Behave's surface rates (Rothermel, Scott & Burgan fuels) by
  minimum travel time over the real ground, crops and buildings, under the hourly wind of a
  real day from a fire-season record. It runs on 40 m pixels of land cover, fuels, crops and
  terrain. Every building footprint is a node, and fire passes between buildings by Hamada
  (`wds/fire/landscape.py`). Tiers 1 / 2 / 3, drawn with probability 0.50 / 0.35 / 0.15, are
  the day's fire-danger class (moisture and wind), not the fire's size.
- Exposure and damage: the front exposes the services along each junction's pipe catchment as
  it passes. A lost structure stops consuming water and leaks, at a rate limited by its meter,
  until crews isolate it. Pumps lose power near the front.
- Response: engines draw the ISO needed fire flow (31.5451 L/s = 500 US gpm) at the consumer
  junctions the fire reaches, and skip sites that have already burned out. How many can work
  at once is drawn per scenario from the range you give in `response.engines`. Ignitions fall
  anywhere in the day.
- Environment: the per-step profile (`per_step_requested_lps`) sets each step's fire draw. A
  step missing from the profile has no fire, even though every burst carries
  `t_end_step` = `horizon_steps`. The env applies `fire.impacts` (leaks, pump outages) every
  step.

The scenarios are in `data/networks/<net>/scenarios/{train,val,eval,stress}/`. Checkpoints are
chosen on val, and the reported result comes from eval. The stress split is a worse fire day
than any in training: top danger class, 12-16 m/s wind and 8-16 h of growth.
[NOTES.md §3](NOTES.md#3-fire-scenarios) lists the files in each split and the corpus checks.
`scripts/validation/scenario_sensitivity.py` measures how each assumption changes the collapse
rate.

## RL framework

```mermaid
flowchart TB
    SC(["<b>Fire scenario</b>: one day from the train corpus"])

    %% subgraphs are declared bottom-up: Mermaid lays them out in reverse order,
    %% so this keeps the environment on top when the two loops are drawn
    subgraph LEARN["PPO learner · scripts/train_ppo.py"]
        direction LR
        BUF["<b>Rollout buffer</b><br/>num_envs days ×<br/>rollout_steps steps"]
        GAE["<b>Advantages</b><br/>GAE"]
        UPD["<b>PPO update</b><br/>clipped objective,<br/>epochs × minibatches"]
        BUF --> GAE --> UPD
    end

    subgraph AGENT["Actor-critic · rl/"]
        direction LR
        TRUNK["<b>Trunk</b><br/>MLP, or GNN<br/>over the pipe graph"]
        ACTOR["<b>Actor</b>, one head<br/>per actuator:<br/>a catalog level"]
        CRITIC["<b>Critic</b><br/>value V(s)"]
        TRUNK --> ACTOR
        TRUNK --> CRITIC
    end

    subgraph ENV["Environment · wds/envs"]
        direction LR
        SIM["<b>EPANET step</b><br/>one hydraulic step<br/>fire flow, leaks, outages"]
        OBS["<b>Observation s</b><br/>pressures, tank levels,<br/>actuators, time, fire"]
        REW["<b>Reward r</b><br/>minus the demand-<br/>weighted deficit<br/>outside 25-55 m"]
        SIM --> OBS
        SIM --> REW
    end

    EVAL(["<b>Evaluation</b>: eval days, paired with do-nothing"])

    SC --> ENV
    ENV -->|"state s, reward r"| AGENT
    AGENT -->|"action a<br/>every step"| ENV
    AGENT -->|"transitions"| LEARN
    LEARN -->|"new weights<br/>every rollout"| AGENT
    LEARN -.->|"checkpoints"| EVAL
```

There are two feedback loops. In the control loop, the agent reads the state at each step and
sets every actuator it controls. EPANET then advances the network one step under the
scenario's fire demand and returns the next state and the reward.

An episode ends after `horizon_steps`. It ends early when the solver fails or returns an
impossible pressure and, once `terminate_below_m` is set, when a consumer junction falls below
that pressure (collapse). Every early end is charged a penalty for each remaining step. With
`solver_failure_is_truncation` and `ppo.bootstrap_truncation` on, a solver failure is not
charged, and the critic values the rest of the day.

In the learning loop, `num_envs` days run in parallel (12 in the template). Every
`rollout_steps` steps (256 in the template), their transitions feed one PPO update, and the
new weights act from the next step on.

Checkpoints are played greedily on the val split, and the one with the lowest mean band deficit
is chosen. That one is reported on the eval split, paired scenario by scenario with do-nothing
and with a static posture (pumps at top speed, every PRV 5 m below its design setpoint). An arm
is reported over several seeds.

`wds.envs.env.make_env(cfg)` builds `WDSEnv`, a `gymnasium.Env` around `EpanetControlEnv`
(`wds/envs/epanet_control.py`), which steps the EPANET toolkit through the day. The
observation holds junction pressures, tank levels and their changes, time features, actuator
settings and status, and the fire request at each junction. A map built from the model
(`build_observation_map`) sets its layout. Each run saves its map, and evaluation checks it
against the loaded model at the first reset.

`scripts/train_ppo.py` trains one categorical head per commandable actuator over a level
catalog (`specs/multi_discrete/action_catalog_md.json`, index 0 = hold). The levels a head may
choose are in `info["action_mask"]` (`wds/envs/mask.py`), which also limits how fast each
actuator can change when `masking.rate_limits` is enabled. Before training,
`scripts/data/build_catalog.py` tries each level alone for one step without a fire, and removes
it if the day ends or a consumer junction drops below 10 m. Combinations of levels are not
tested.

Policies use an MLP or a sum-aggregation GNN trunk (`rl/model_factory.py`). With the GNN, each
actuator's head also reads the two junctions it sits between.

The reward (the training config's `env` block) is the negative demand-weighted band deficit in
metres: how far each consumer junction sits outside [25, 55] m, weighted by its base demand
(burned homes excluded) plus fire demand, under pressure-dependent analysis. Scaling the
observations (`env.observation_norm`) is off by default. Artifacts carry reward, design, corpus
and code fingerprints, and the paired comparison warns when they disagree.

## Installation

You need Python 3.10 or later. The tests run on Python 3.13 with the exact versions in
`requirements-lock.txt`. Install those to reproduce them, as CI does on every push:

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt && pip install -e . --no-deps
# or, with minimum versions only: pip install -e ".[dev]"
python -m pytest -q
```

The core dependencies are JAX, Flax, Optax, Gymnasium, WNTR (which bundles the EPANET
toolkit), NumPy, SciPy, pandas and PyYAML, plus rasterio, pyproj and requests for the fire
landscape.

Run every command from the repository root. NOTES.md covers the Windows encoding settings
([§7](NOTES.md#7-operational-pitfalls)) and thread caps for training runs sharing a machine
([§5](NOTES.md#5-training)).

## Repository layout

```
wds/envs/           env.py (WDSEnv, make_env), epanet_control.py (simulator core) with
                    epanet_toolkit.py, epanet_scenario.py and epanet_scoring.py,
                    catalog.py, mask.py, vector_env.py
wds/paths.py        config path resolution
wds/graph_spec.py   the pipe graph a GNN policy is built on
wds/scenarios/      scenario specs, JSONL libraries, severity labels
wds/fire/           wildfire impact chain: Behave fuels and surface spread, hazard,
                    exposure, damage and response
rl/                 the algorithm: MLP/GNN actor-critics, PPO update and epochs, reward
                    scaling, rollout buffer and GAE
scripts/            trainer (train_ppo.py, train_common.py), evaluators,
                    select_checkpoint.py (the checkpoint choice on val),
                    episodes.py (the one episode loop every evaluator plays),
                    paired_stats.py (the paired comparison against the baselines),
                    provenance.py (fingerprints), runs.py (run cache), common.py
                    (logging, workers, config loading)
scripts/data/       landscape download, scenario generation and severity labels, the
                    action catalog, per-scenario labels
scripts/validation/ solver stress test, scenario sensitivity
scripts/analysis/   run_health.py: training health and paired eval per run;
                    seed_summary.py: one arm across its seeds
figures/            fire_dashboard/: browse a scenario corpus in a browser
data/networks/<net>/   <net>.inp, scenario_config.yaml, optional actuator_spec.yaml; not shipped
    configs/        training configs (env and reward, PPO, network)
    specs/          scored junction sets, multi-discrete catalog
    landscape/      fire landscape (fetch_landscape.py)
    scenarios/      train/, val/, eval/, stress/
templates/          the scenario and training configs to copy for a new network
references/         reference papers
tests/              pytest suite
```

The trainer writes `runs/<net>/<run name>/` (`--seed` appends `_s<seed>`), where
`eval_policy.py` adds `eval_md_<set>.json`. The trainer and evaluators skip work whose inputs
are unchanged; `--force` redoes it.

## Acknowledgements

This work was supported by OpenAI through the MIT Generative AI Impact Consortium (MGAIC).

This project builds on the following open-source software:

- EPANET for hydraulic simulation: Rossman, L., Woo, H., Tryby, M., Shang, F., Janke, R.,
  Haxton, T. (2020). *EPANET 2.2 User Manual*. U.S. EPA, EPA/600/R-20/133.
- WNTR, which loads the network and wraps the EPANET toolkit: Klise, K. A., Bynum, M.,
  Moriarty, D., Murray, R. (2017). A software framework for assessing the resilience of
  drinking water systems to disasters with an example earthquake case study. *Environmental
  Modelling & Software* 95, 420-431. doi:10.1016/j.envsoft.2017.06.022.
- Gymnasium, the environment interface. It is the Farama Foundation's maintained successor
  to OpenAI Gym: Towers, M., et al. (2024). Gymnasium: a standard interface for reinforcement
  learning environments. arXiv:2407.17032.
- JAX, which runs the policy and PPO computations: Bradbury, J., et al. (2018). JAX: composable
  transformations of Python+NumPy programs. github.com/jax-ml/jax.
- Flax, for the networks: Heek, J., et al. Flax: a neural network library and ecosystem for JAX.
  github.com/google/flax.
- Optax, for the optimisers: DeepMind et al. (2020). The DeepMind JAX ecosystem.
  github.com/google-deepmind.
