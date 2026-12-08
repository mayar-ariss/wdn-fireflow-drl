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
        s1["<b>1. Network model</b><br/>WDSRD model with<br/>synthetic demand<br/><code>build_network_demand.py</code>"]
        s2["<b>2. Actuator design</b><br/>5 pumps, 7 PRVs<br/>(external input)<br/><code>onboard_network.py</code>"]
        s3["<b>3. Fire scenarios</b><br/>5000 train · 300 eval<br/>50 stress<br/><code>generate_scenarios.py</code>"]
        s4["<b>4. Data checks</b><br/><code>preflight_data.py</code>"]
        s1 --> s2 --> s3 --> s4
    end
    subgraph P2["Learning"]
        direction TB
        s5["<b>5. Train PPO agent</b><br/>pump speeds and<br/>PRV setpoints<br/>over a 288-step day<br/><code>train_ppo.py</code><br/><code>train_ppo_cont.py</code>"]
        s6["<b>6. Baseline</b><br/>design setpoints<br/>held (do-nothing)<br/><code>eval_baselines.py</code>"]
        s5 ~~~ s6
    end
    subgraph P3["Results"]
        direction TB
        s7["<b>7. Evaluation</b><br/>agent vs baseline<br/>on each scenario<br/><code>eval_policy.py</code>"]
        s8["<b>8. Figures</b><br/><code>figures/</code>"]
        s7 --> s8
    end
    P1 --> P2 --> P3
```

Commands for each step are in [Quick start](#quick-start); [Replacing the actuator design](#replacing-the-actuator-design)
covers step 2.

## Network

| name | utility | town, county | WDSRD id | demand-realisation id |
|---|---|---|---|---|
| `morganfield` | Morganfield Water Works | Morganfield, Union County, KY | `ky3` | `Network-KY3` |

The model comes from the Water Distribution System Research Database (WDSRD); the town
identification comes from the `salhab_netmatch` matching of WDSRD models to KyGIS water
lines. `scripts.common.NETWORKS` is a closed set holding only `morganfield`, and every
config-resolution path rejects any other network name.

- `data/inp/morganfield.inp`: the published WDSRD export.
- `data/inp/morganfield_bare.inp`: the passive skeleton with synthetic demand written in.
  `netprep.passive_model` removes every pump, valve and control and the raw-water intake;
  a pump or valve whose flange nodes coincide is contracted to one junction, one whose
  ends lie apart is bridged by an open pipe, so no demand node is lost. Tanks stay.
- `data/networks/morganfield/morganfield.inp`: the actuated model the environment runs,
  with 12 actuators described in `actuator_spec.yaml` beside it (5 pumps and 7 PRVs, two
  of them held-closed isolators outside the action space; its `verified:` block records
  the band check over the 24 h cycle). Episodes start with the tanks full. The actuator
  design is produced outside this repository (see *Replacing the actuator design*).

Only the 259 consumer junctions (`J-*`) are scored and can burn; the other junctions of
the actuated model are pump flanges (`I-Pump-*`) and the split nodes each actuator sits
between (`MA_*`, `MB_*`).

## Demand

`netprep/` ports the network and demand code (`cl_wdn`) of the sibling research
repository `salhab_tunable` with its RNG streams preserved, so for the same categories it
reproduces that repository's generator bit for bit. The generator is a top-down
cyclostationary NORTA model (Kossieris et al. 2019) with skewed-Gaussian category shapes
of SIMDEUM lineage, per-node phase jitter, log-normal AR(1) noise and a CV aggregation
scaling law: 288 steps of 5 minutes, seed 0, base demand reallocated by pipe length over
every junction with the system total conserved. The shipped demand takes its categories
(residential, commercial, industrial) from `data/fireflow/classes_morganfield.json`
(`--category-map-dir`) instead of the generator's own draw.

The realisation is keyed to the network name through `zlib.crc32`, and the name that
reproduces `salhab_tunable`'s realisation is its id `Network-KY3`, not the local slug: resolve
names through `netprep.tunable_id()` (`netprep.load()` does this).
`scripts/data/build_network_demand.py` writes one 288-point pattern per junction plus base
demands into the `.inp` and verifies them through WNTR. `tests/test_netprep.py` checks
parity against `../salhab_tunable` when that repository sits beside this one.

## Fire scenarios

`scripts/data/generate_scenarios.py` reads `data/networks/morganfield/scenario_config.yaml`
(template: `data/scenario_configs/morganfield_wildfire.yaml`). Each scenario is one fire:

- one consumer junction ignites and a circular front spreads from it at
  `fire.spread_rate_m_per_h` (150 m/h) by geographic distance over `[COORDINATES]`;
- every consumer junction the front reaches burns and draws `fire.fire_flow_per_node_lps`
  (31.5451 L/s = 500 US gpm); every consumer junction is a hydrant site;
- severity tiers 1 / 2 / 3, drawn with probability 0.50 / 0.35 / 0.15, cap the fire at
  1 / 3 / 5 burning junctions (`fire.tier_overrides`);
- the per-step request profile (ramp up, plateau, ramp down) is authoritative, and
  structural-damage leakage is not modelled.

`data/networks/morganfield/scenarios/{train,eval,stress}/` holds 5000 / 300 / 50
scenarios (seed 42): `scenarios.jsonl`, `scenarios_index.json`, `fire_events.csv`,
`fire_manifest.csv` and `scenario_severity.json` (tier, peak draw and a volume-feasibility
certificate per scenario, written by `scripts/data/label_scenario_severity.py`).
`docs/fire_spread_model.md` sets out a fuel-, terrain- and weather-driven spread model to
replace the circular front.

## Environment, actions and reward

`wds.envs.env.make_env(cfg)` builds `WDSEnv`, a `gymnasium.Env` around `EpanetControlEnv`
(`wds/envs/epanet_control.py`), which steps the EPANET toolkit through the day. The
observation holds junction pressures, tank levels and their changes, time features,
actuator settings and status, and the per-junction fire request, laid out by the spec
directory's `observation_map.json` and checked against the loaded model at the first reset.

- **Multi-discrete** (`scripts/train_ppo.py`): one categorical head per commandable
  actuator over a level catalog (`specs/multi_discrete/action_catalog_md.json`, index 0 =
  hold), with a per-actuator rate-limit mask (`wds/envs/mask.py`) in `info["action_mask"]`.
- **Continuous** (`scripts/train_ppo_cont.py`, `wds/envs/continuous.py`): one action in
  [-1, 1] per actuator, a position relative to the design,
  `target = clip(design + a * scale, lo, hi)`, approached by at most one rate-limit step
  per interval, so `a = 0` holds the design. `specs/continuous/` covers pumps and PRVs,
  `specs/continuous_v2/` the PRVs only.

The top-level configs use one of two rewards (`env_hinge_dda.yaml` repeats the hinge
reward under demand-driven analysis). `configs/env.yaml` pays in-band income (fraction of
consumer junctions inside [25, 55] m) plus fire-delivery income (delivered over requested
fire flow). `configs/env_hinge.yaml` pays the negative demand-weighted band deficit in
metres (each junction weighted by its base plus fire demand) on normalised observations.
In both, negative pressure at a consumer junction ends the episode with an absorbing
penalty for every remaining step. Artifacts carry reward, design, corpus and code
fingerprints, and the paired comparison against do-nothing warns when they disagree.
Policies use an MLP or a sum-aggregation GNN trunk (`rl/model_factory.py`).

## Installation

Python 3.10 or later; the reference environment is a conda environment named `wdsrl`
with Python 3.13.

```bash
conda create -n wdsrl python=3.13
conda activate wdsrl
pip install -e ".[dev,figures]"
```

Core dependencies: JAX, Flax, Optax, Orbax, Gymnasium, WNTR (which bundles the EPANET
toolkit), NumPy, SciPy, pandas, PyYAML, Matplotlib; the `figures` extra adds svgpath2mpl,
pyproj and pillow. Run every command from the repository root; scripts that import the
repository packages put the root first on `sys.path`, so another installed checkout cannot
shadow `scripts`, `wds` or `rl`. On Windows, set `PYTHONIOENCODING=utf-8 PYTHONUTF8=1` for
onboarding. When several trainers
share a machine, cap their thread pools with `OMP_NUM_THREADS=2` and
`XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"`.

## Repository layout

```
netprep/            network stripping (passive_model) and synthetic demand
wds/envs/           env.py (WDSEnv, make_env), epanet_control.py, continuous.py,
                    catalog.py, mask.py, vector_env.py, observation helpers
wds/scenarios/      scenario specs, JSONL libraries, severity labels
rl/                 MLP/GNN actor-critics, PPO losses, rollout buffer and GAE
scripts/            trainers, evaluators, common.py (network pin, config resolution,
                    hashing, fingerprints), config loader, EPS helpers, run logging
scripts/data/       demand, onboarding, scenario generation and severity labels, action
                    catalogs and specs, fire-flow capacity, per-scenario baselines,
                    preflight
scripts/validation/ reward-config check, feasibility gate, solver stress test
scripts/analysis/   post-run diagnostics and paired comparisons
figures/            fig1/, fig2/ (simulation helpers), fig3/, fig_panel/ (fig3's hydraulics
                    cache), anim/, rl/ (multi-discrete run figures),
                    common.py, assets/ (actuator glyphs)
data/inp/           published model and skeleton with demand
data/fireflow/      fire-flow capacity theory, demand classes, EPANET capacity sweep
data/scenario_configs/  fire-scenario templates
data/networks/morganfield/   actuated model, actuator_spec.yaml, scenario_config.yaml
    configs/        env*.yaml (dynamics, reward), scenarios.yaml, multi-discrete 1_-5_,
                    continuous c*_ and h1_*, baseline configs
    specs/          observation map, action catalogs, graph spec, continuous action specs
    scenarios/      train/, eval/, stress/
data/pump_prv_networks/  six other WDSRD pump+PRV networks with demand (not loaded)
docs/, references/  fire-spread model design note; reference papers
tests/              pytest suite
```

Trainers write `runs/morganfield/<run name>/` (`--seed` appends `_s<seed>`), where
`eval_policy.py` adds `eval_md_<set>.json`. Trainers and evaluators skip work whose inputs
are unchanged; `--force` redoes it.

## Quick start

```bash
python scripts/data/preflight_data.py                     # data and contract checks
python scripts/validation/validate_reward_config.py --config data/networks/morganfield/configs/h1_prv_hinge.yaml
python scripts/data/build_network_demand.py --category-map-dir data/fireflow   # -> data/inp/morganfield_bare.inp
python scripts/data/generate_scenarios.py --config data/networks/morganfield/scenario_config.yaml
python scripts/data/label_scenario_severity.py -n morganfield   # scenario_severity.json per split
python scripts/data/compute_scenario_baselines.py --network morganfield   # train labels; continuous configs need them

# training, both tracks
python scripts/train_ppo.py      --config data/networks/morganfield/configs/1_mlp_ppo_small_md.yaml --seed 42
python scripts/train_ppo_cont.py --config data/networks/morganfield/configs/h1_prv_hinge.yaml --num-envs 12 --seed 42

# do-nothing bar under the same reward, then a paired evaluation against it
python scripts/eval_baselines.py --config data/networks/morganfield/configs/h1_bar.yaml --output-dir runs/morganfield/baselines_hinge
python scripts/eval_policy.py --run-dir runs/morganfield/morganfield_h1_prv_hinge_s42 \
    --baseline runs/morganfield/baselines_hinge/baseline_results_md_full.json

# figures; figures/rl/make_rl_figures.py reads trained multi-discrete runs under runs/morganfield/
python figures/fig1/make_fig1a.py                # -> figures/fig1/fig1a.{png,pdf}
python figures/fig_panel/compute_panel_data.py   # -> figures/fig_panel/fig1_data.{npz,json} (fig3's hydraulics row)
python figures/fig3/make_fig3.py                 # -> figures/fig3/fig_corpus.{png,pdf}
python figures/anim/make_zoned_animation.py      # -> figures/anim/morganfield_cycle.gif

python -m pytest -q                              # add -m "not slow" to skip smoke runs
```

## Replacing the actuator design

A replacement drops in as `data/networks/morganfield/morganfield.inp` plus an
`actuator_spec.yaml` with `design_flow_lps` set to the rated duty of every pump,
`max_safe_pressure_m` on every PRV, `isolat` in the role of every isolator and a
`verified:` block. Regenerate in this order, with `PYTHONIOENCODING=utf-8 PYTHONUTF8=1`:

```bash
python scripts/data/onboard_network.py --inp data/networks/morganfield/morganfield.inp \
    --output-dir data/networks/morganfield/ --skip-scenarios
python scripts/data/rebuild_md_catalogs.py
python scripts/data/screen_catalog_viability.py
python scripts/data/build_catalog_v11.py
python scripts/data/build_continuous_spec.py
python scripts/data/build_continuous_spec.py --prv-only --extra-features   # specs/continuous_v2
python scripts/data/build_continuous_spec.py --scenario-baseline           # specs/continuous_sb
```

Then re-run `label_scenario_severity.py`, `compute_scenario_baselines.py`, the baselines
and `compute_panel_data.py --refresh`: they belong to the design they measure.
