# wdn-fireflow-drl

Deep reinforcement learning control of Kentucky water distribution networks under
wildfire fire-flow demand. A PPO agent sets pump speeds and pressure-reducing-valve (PRV)
setpoints on an EPANET model, one decision per EPANET hydraulic step (shorter when a tank
event falls inside it) over an episode of `horizon_steps` steps, while a wildfire draws
fire flow from hydrants. The objective is to avoid pressure collapse while keeping customer
pressures inside the 25-55 m service band.

The package holds a fire-scenario generator, a Gymnasium environment around the EPANET
toolkit, JAX/Flax PPO trainers for a multi-discrete and a continuous action track, evaluation
and baseline tools, and figure scripts. Project rules and conventions are in [NOTES.md](NOTES.md).

## Pipeline

```mermaid
flowchart LR
    subgraph P1["Data"]
        direction TB
        s1["<b>Network model</b><br/>pumps, PRVs<br/>demand"]
        s2["<b>Wildfire scenarios</b><br/>train<br/>eval<br/>stress"]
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

[Quick start](#quick-start) has the commands for each stage.

## Network

The repository ships no network. The input format is being redone for the rebuilt networks
this project will train on; until it is settled, a network `<net>` drops in as what the code
reads today ([NOTES.md §2](NOTES.md#2-network-model-and-data) has the build order):

- `data/networks/<net>/<net>.inp`: the model the environment runs, with its demand written
  in. Every pump and every PRV in it is an actuator;
- `scenario_config.yaml` and `configs/<run>.yaml` beside it, copied from `templates/` and
  filled in;
- `specs/customer_junctions*.json`, the scored junction set, written by hand (no script
  writes it yet). The observation map and the GNN graph are built from the `.inp`;
- `landscape/` (`fetch_landscape.py`) and `scenarios/` (`generate_scenarios.py`);
- optionally `actuator_spec.yaml`: catalog builds drop a PRV whose `role` contains `isolat`,
  and the animation draws the devices it lists.

Episodes start with the tanks full. The actuator design is produced outside this repository.

Only consumer junctions (`J-*`) are scored; the other junctions of an actuated model are pump
flanges (`I-Pump-*`) and the split nodes each actuator sits between (`MA_*`, `MB_*`). A fire
can be placed at any junction except the ends of pump and PRV links.

## Demand

The demand is fixed data: base demands and their patterns, written into
`data/networks/<net>/<net>.inp`. This repository does not generate or regenerate it. Figure 1
also reads `data/fireflow/classes_<net>.json`, each junction's demand category, to colour
its traces.

## Fire scenarios

`scripts/data/generate_scenarios.py` reads `data/networks/<net>/scenario_config.yaml`,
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

`data/networks/<net>/scenarios/{train,eval,stress}/` holds the scenarios. The stress split
is a worse fire day than any in training (top danger class, 12-16 m/s wind, 8-16 h of
growth). [NOTES.md §3](NOTES.md#3-fire-scenarios) lists the files in each split and the
corpus checks, and `docs/fire_impact_chain.md` brackets each assumption's effect on the
collapse rate.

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
    LEARN -->|"new weights<br/>every 512 steps"| AGENT
    LEARN -.->|"checkpoints"| EVAL
```

Two feedback loops run. In the **control loop**, each step the agent reads the state and sets
every actuator it controls; EPANET advances the network one step under the scenario's fire
demand and returns the next state and the reward. An episode ends after `horizon_steps`, or early when
a consumer junction loses pressure (collapse, charged an absorbing penalty for every
remaining step); a solver failure ends it as a truncation, valued by the critic. In the
**learning loop**, twelve days run in parallel, and every 512 steps their transitions feed
one PPO update whose new weights act from the next step on. Checkpoints are evaluated
greedily on the eval split, paired scenario by scenario with the do-nothing baseline.

`wds.envs.env.make_env(cfg)` builds `WDSEnv`, a `gymnasium.Env` around `EpanetControlEnv`
(`wds/envs/epanet_control.py`), which steps the EPANET toolkit through the day. The
observation holds junction pressures, tank levels and their changes, time features,
actuator settings and status, and the per-junction fire request, laid out by a map built
from the model (`build_observation_map`). A run saves its map, and evaluation checks it
against the loaded model at the first reset.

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

The reward (the training config's `env` block) is the negative demand-weighted band deficit in
metres: how far each consumer junction sits outside [25, 55] m, weighted by its base plus
fire demand, under pressure-dependent analysis and on normalised observations. Artifacts
carry reward, design, corpus and code fingerprints, and the paired comparison against
do-nothing warns when they disagree.

## Installation

Python 3.10 or later. The tests are run with Python 3.13 and the exact versions in
`requirements-lock.txt`; install those to reproduce them (CI does, on every push):

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt && pip install -e . --no-deps
# or, with minimum versions only: pip install -e ".[dev,figures]"
```

Core dependencies: JAX, Flax, Optax, Orbax, Gymnasium, WNTR (which bundles the EPANET
toolkit), NumPy, SciPy, pandas, PyYAML, Matplotlib; the `figures` extra adds svgpath2mpl,
pyproj and pillow. Run every command from the repository root. NOTES.md covers the
Windows encoding settings ([§7](NOTES.md#7-operational-pitfalls)) and thread caps for
trainers sharing a machine ([§5](NOTES.md#5-training)).

## Repository layout

```
wds/envs/           env.py (WDSEnv, make_env), epanet_control.py (simulator core) with
                    epanet_toolkit.py, epanet_scenario.py and epanet_scoring.py,
                    continuous.py, catalog.py, mask.py, vector_env.py
wds/paths.py        config path resolution
wds/scenarios/      scenario specs, JSONL libraries, severity labels
wds/fire/           wildfire impact chain: Behave fuels and surface spread, hazard,
                    exposure, damage and response
rl/                 MLP/GNN actor-critics, PPO losses, rollout buffer and GAE
scripts/            trainers (train_common.py holds what both share), evaluators,
                    episodes.py (the one episode loop every evaluator plays),
                    paired_stats.py (the paired comparison against do-nothing),
                    provenance.py (fingerprints), runs.py (run cache), common.py
                    (logging, workers, config loading), config loader, EPS helpers
scripts/data/       scenario generation and severity labels, action catalogs and
                    specs, per-scenario labels
scripts/validation/ reward-config check, solver stress test
scripts/analysis/   run_health.py: training health and paired eval per run
figures/            fig1/, anim/, common.py, assets/ (actuator glyphs)
data/fireflow/      classes_<net>.json demand classes (fig1); not shipped
data/networks/<net>/   <net>.inp, scenario_config.yaml, optional actuator_spec.yaml; not shipped
    configs/        training configs (env and reward, PPO, network)
    specs/          scored junction sets, multi-discrete catalog, continuous action spec
    landscape/      fire landscape (fetch_landscape.py)
    scenarios/      train/, eval/, stress/
templates/          the scenario and training configs to copy for a new network
docs/, references/  fire-spread model design note; reference papers
tests/              pytest suite
```

Trainers write `runs/<net>/<run name>/` (`--seed` appends `_s<seed>`), where
`eval_policy.py` adds `eval_md_<set>.json`. Trainers and evaluators skip work whose inputs
are unchanged; `--force` redoes it.

## Quick start

```bash
python scripts/validation/validate_reward_config.py --config data/networks/<net>/configs/<run>.yaml
python scripts/data/generate_scenarios.py --config data/networks/<net>/scenario_config.yaml   # + severity, corpus.json
python scripts/data/compute_scenario_baselines.py --config data/networks/<net>/configs/<run>.yaml   # train labels; continuous configs need them

# training, both tracks (action_space.type picks the track)
python scripts/train_ppo.py --config data/networks/<net>/configs/<md run>.yaml --seed 42
python scripts/train_ppo.py --config data/networks/<net>/configs/<continuous run>.yaml --num-envs 12 --seed 42

# do-nothing bar under the same reward, then a paired evaluation against it
python scripts/eval_baselines.py --config data/networks/<net>/configs/<md run>.yaml --output-dir runs/<net>/baselines_hinge
python scripts/eval_policy.py --run-dir runs/<net>/<run name>_s42 \
    --baseline runs/<net>/baselines_hinge/baseline_results_md_full.json

# figures
python figures/fig1/make_fig1a.py <net>                # -> figures/fig1/fig1a.{png,pdf}
python figures/anim/make_zoned_animation.py -c data/networks/<net>/configs/<run>.yaml   # -> figures/anim/<net>_cycle.gif

python -m pytest -q
```

## Acknowledgements

This work was supported by OpenAI through the MIT Generative AI Impact Consortium (MGAIC).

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
