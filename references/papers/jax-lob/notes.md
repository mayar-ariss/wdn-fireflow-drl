# JAX-LOB: A GPU-Accelerated limit order book simulator to unlock large scale reinforcement learning for trading

arXiv 2308.13289 · Sascha Frey, Kang Li, Peer Nagy, Silvia Sapora, Chris Lu, Stefan Zohren,
Jakob Foerster, Anisoara Calinescu, 2023 (ICAIF 2023) · paper licence: CC BY 4.0 · code:
github.com/KangOxford/jax-lob (**no licence**: all rights reserved). Sections cited by § number
of the paper; `paper.md` is a text extraction of `paper.pdf`.

**Status here:** a reference for one open question: should this project's DRL
training run on a JAX hydraulic environment on the GPU instead of EPANET on the CPU? Nothing
is built. JAX-LOB is never a dependency, and its code is never copied, ported or closely
paraphrased, because the code has no licence. The order-book domain itself does not transfer;
the engineering pattern does.

## Licence and maintenance (not re-checked here)

| Question | Answer |
|---|---|
| Code licence | None (no LICENSE file, none detected by GitHub, none in the README). Reading is fine; using or adapting the code is not licensed. |
| Paper licence | CC BY 4.0. Keeping the PDF here with attribution is fine. |
| Maintenance | Frozen snapshot: 7 commits, 2023-10-20 to 2023-10-22, pinned to JAX 0.4.11 and CUDA 12.1. The README's `pip install jaxlob` points to no PyPI package. |
| Successors | `KangOxford/AlphaTrade` (same authors, no licence). `vmohl/JaxMARL-HFT` (Apache-2.0, ICAIF 2025, multi-agent), the only licensed descendant. |

## What the paper does

The order book is written as pure JAX functions on fixed-shape arrays, so `vmap` runs
thousands of independent books in parallel on one GPU (§4). Control flow uses
`lax.while_loop`, `lax.switch` and `lax.scan`. The book is wrapped as a gymnax environment
(§5), and PPO is trained with the PureJaxRL pattern, with rollouts and updates on the GPU
(§6).

## Claims, with the numbers that matter for this project

1. **One environment on a GPU is slow.** A single book takes 0.08-0.25 ms per message
   (Tables 1 and 3). At 10 parallel environments a step takes 13.8 ms on the GPU, against
   3.5 ms for their CPU environment (Table 6).
2. **The GPU wins only with many environments.** A step takes 0.66 ms at 1,000 parallel
   environments and 0.46 ms at 10,000 (Table 6). Per message the GPU beats a CPU core only
   above about 1,000 books (§4.3, Table 5). Gains flatten beyond that and are capped by GPU
   memory (§5.3).
3. **Keeping everything on the GPU adds more.** Training runs at 550 against 74 steps/s, a
   7x speedup (A40 against a 32-core EPYC, 1,000 environments, batch 10,000, 4 epochs of
   4 minibatches; §6.2). That is more than the 5x of the environment alone, because no data
   crosses between CPU and GPU.
4. **`vmap` executes every branch.** Conditionals become selects, so every step costs as much
   as its slowest branch, and per-type timings become identical (§4.3, Table 4).
5. **Fixed shapes via padding.** Episodes of variable length are pre-loaded as fixed windows
   padded with zeros that are never processed (§5.1.1).
6. **The RL result is in-sample only**: one day of data, no out-of-sample test (§6.3). The
   paper is evidence about speed, not about policy quality.

## Why it is relevant here

This project's rollouts are bound by EPANET: one CPU solve per environment per 5-minute step,
with a small MLP (or GNN) policy at a batch of 12-16 environments (`num_envs` in the
training configs). That is claim 1 seen
from our side: the GPU never gets enough work, so moving the policy to it does not speed up
the loop. Throughput in turn bounds how many seeds, training steps and evaluation scenarios
a study can afford. Claim 2 says the fix is not a faster GPU but about a thousand
environments in parallel, which EPANET on the CPU cannot provide.

The policy side is already JAX: flax networks, a jitted PPO update (`rl/ppo.py`) and a jitted
rollout step (`make_rollout_step_md` in `rl/networks.py`, `make_rollout_step_cont` in
`rl/networks_cont.py`). The missing piece is the environment.

## How the pattern maps onto a hydraulic environment

- **State**: heads, flows, tank levels and device settings on a fixed topology (the shipped
  morganfield model has 298 junctions, 388 pipes, 3 tanks, 3 reservoirs, 5 pumps and
  7 PRVs). Fixed shapes come for free.
- **Solver**: one hydraulic step is a Newton solve by the global gradient algorithm
  (Todini-Pilati), as EPANET does. The linear system is symmetric positive definite and small
  enough for a dense batched Cholesky. `../salhab_tunable/design/hydraulics.py` is already a JAX
  version: double precision, Newton in `lax.while_loop`, differentiable through
  `lax.custom_root`. It handles pipes and throttle valves at steady state; a pump enters only
  as an optional constant head gain per edge, and pump curves are deferred there.
- **Device logic is claim 4's problem.** EPANET switches PRV states (active, open, closed),
  check valves, pump shutoff and tank full/empty inside its iterations. Under `vmap` these
  become `jnp.where` selects. A `while_loop` runs until the slowest environment in the batch
  converges, so a fixed iteration count with a per-environment convergence flag is the
  predictable choice.
- **Time**: a fixed 5-minute step with explicit tank integration. EPANET instead inserts
  intermediate steps at tank and control events, so this env's step counter falls behind
  the clock by up to one interval (see `pattern_index_by_clock` in
  `wds/envs/epanet_control.py`). The two are different semantics, and the difference has to
  be measured.
- **Scenarios** pre-loaded like claim 5's windows: each fire is a few burning junctions with a
  288-step request profile, so the corpus fits on the GPU as sparse arrays.
- **Pump control rules**, if a design carries any (the shipped model has none), and
  pressure-dependent demand (Wagner PDA 25 / 0.1 / 0.5) must be part of the JAX step too.

## What the paper does not settle for us

- **Precision.** The book is int32. Hydraulics needs float64 to converge to millimetres, and
  consumer GPUs such as the RTX 4090 run float64 at about 1/64 of their float32 rate. Whether
  float32 (or mixed precision) holds 1e-3 m accuracy here is untested, and it decides whether
  the GPU speedup survives.
- **Fidelity.** JAX-LOB benchmarks speed, not agreement with a reference simulator. Here the
  design, the scenario corpus and every evaluation are defined in EPANET, so a JAX environment
  is only usable if it matches EPANET step for step on the normal day and on the fire corpus.
- **Hardware.** Its numbers are on a 2080 Ti and an A40; ours is an RTX 4090 Laptop GPU, used under WSL.

## Possible next step (not started)

The morganfield design is provisional, so wait until its device set is final, then prototype
a JAX step for it: pipes, floating tanks, pumps and PRVs. Then measure two things:

1. per-step pressures against EPANET (target within 1e-3 m) on the normal day and a sample of
   fire scenarios, in float64 and in float32;
2. steps per second against the number of parallel environments (10, 100, 1,000, 10,000) on
   the 4090, against the current EPANET env.

Go only if both hold. A differentiable solver would also allow gradient-based policy learning
through the physics. That is not in the paper and is speculative here.
