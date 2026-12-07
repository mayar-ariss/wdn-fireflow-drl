"""Behavior-cloning warm-start from the fire-gated posture expert.

The expert is a mask-legal global PRV offset applied by the one-bit
fire-gated controller (offset while any fire is active, restore after). BC
clones that expert into the policy BEFORE PPO, converting rare-event
DISCOVERY (all-or-nothing rescues) into REFINEMENT.

The expert is a WALK, not a jump: it moves one rate-limit-legal grid step
toward its target every env step (target = ``expert_delta_m`` while fire is
active, 0 otherwise), so every cloned action is mask-legal by construction.
It walks each PRV toward design+delta on the factored multi-discrete catalog.

Direction is a per-network config (``expert_delta_m``); measure it with a
posture test, never assume it.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

HOLD = 0


# --------------------------------------------------------------------------
# experts
# --------------------------------------------------------------------------

def _factored_expert(env, fire_active: bool, delta_target: float,
                     designs: Dict[int, float], valve_max_delta: float) -> np.ndarray:
    """Per-PRV one-step walk toward design+target on the factored catalog.

    The expert ASSERTS the desired level EVERY step (a same-value write at
    target, but a non-hold LABEL). A walk-then-hold expert emits non-hold on
    only a few percent of steps, so BC accuracy measures the hold base rate and
    the clone's greedy policy collapses to do-nothing.
    """
    cat = env.catalog
    settings = np.asarray(env._read_current_settings(), dtype=float)
    action = np.zeros(cat.n_actuators, dtype=np.int64)
    tgt_delta = float(delta_target) if fire_active else 0.0
    for k, d in designs.items():
        cur = float(settings[k])
        tgt = min(max(d + tgt_delta, 2.0), 60.0)
        # ASSERT every step (see the docstring): the
        # label is the rate-legal level nearest the target — at target that is
        # the current level's own index, a same-value write, never HOLD.
        want = cur if abs(tgt - cur) < 1.25 else (
            cur + (valve_max_delta if tgt > cur else -valve_max_delta))
        best, best_d = HOLD, np.inf
        for j in range(1, cat.max_levels):
            v = float(cat.values[k, j])
            if not cat.valid_mask[k, j] or np.isnan(v):
                continue
            if abs(v - cur) > valve_max_delta + 1e-9:
                continue
            dd = abs(v - want)
            if dd < best_d:
                best, best_d = j, dd
        if best != HOLD:
            action[k] = best
    # pumps: assert the max level every step
    from wds.envs.catalog import ACTUATOR_TYPE_PUMP
    for k in range(cat.n_actuators):
        if int(cat.actuator_types[k]) == ACTUATOR_TYPE_PUMP:
            vals = [(float(cat.values[k, j]), j) for j in range(1, cat.max_levels)
                    if cat.valid_mask[k, j] and not np.isnan(float(cat.values[k, j]))]
            if vals:
                action[k] = max(vals)[1]
    return action


def make_expert(env, expert_cfg: Dict[str, Any]):
    """Return ``expert(info) -> action`` for whichever track ``env`` is."""
    delta = float(expert_cfg.get("expert_delta_m", 5.0))
    import wntr

    from wds.envs.catalog import ACTUATOR_TYPE_PUMP

    core = env.core if hasattr(env, "core") else env
    wn = wntr.network.WaterNetworkModel(str(core.inp_path))
    designs = {k: float(wn.get_link(str(env.catalog.actuator_ids[k])).initial_setting)
               for k in range(env.catalog.n_actuators)
               if int(env.catalog.actuator_types[k]) != ACTUATOR_TYPE_PUMP}
    vmax = float(expert_cfg.get("valve_max_delta", 2.6))
    return lambda info: _factored_expert(
        env, float(info.get("fire_req_total_lps", 0.0)) > 0.0, delta, designs, vmax)


# --------------------------------------------------------------------------
# dataset + pretraining
# --------------------------------------------------------------------------

def collect_dataset(env, scenarios: List[dict], expert_cfg: Dict[str, Any],
                    n_episodes: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """epsilon-DAgger collection.

    Pure expert rollouts put every fire-time state at the OFFSET posture, so
    the state "fire AND still at design" -- exactly what a greedy rollout
    faces at fire onset -- is almost absent and the clone defaults to
    assert-design off-manifold. The behavior policy is therefore an
    epsilon-mixture (expert with prob 1-eps, a random mask-legal action with
    prob eps), while the STORED LABEL is always the expert's recommendation
    from the visited state, so the manifold's complement gets labeled too.
    """
    expert = make_expert(env, expert_cfg)
    eps = float(expert_cfg.get("explore_eps", 0.3))
    gamma = float(expert_cfg.get("gamma", 0.997))
    rng = np.random.default_rng(int(expert_cfg.get("explore_seed", 7)))
    obs_buf: List[np.ndarray] = []
    act_buf: List[np.ndarray] = []
    move_buf: List[bool] = []
    ret_buf: List[float] = []   # per-step discounted MC returns (critic warm-start)
    returns = []
    for i in range(min(n_episodes, len(scenarios))):
        spec = scenarios[i]
        spec = spec.to_dict(include_hash=True) if hasattr(spec, "to_dict") else spec
        obs, info = env.reset(options={"scenario": spec})
        ret, steps = 0.0, 0
        ep_rewards: List[float] = []
        for _ in range(int(spec.get("horizon_steps", 288))):
            label = expert(info)
            prev = getattr(collect_dataset, "_prev_label", None)
            obs_buf.append(np.asarray(obs, dtype=np.float32))
            act_buf.append(np.asarray(label, dtype=np.int64))
            # a MOVE sample changes the commanded posture vs the previous
            # label -- the decision boundary lives in these (rare) samples
            move_buf.append(bool(prev is not None and not np.array_equal(label, prev)))
            collect_dataset._prev_label = np.asarray(label)
            if rng.random() < eps:
                mask = np.asarray(info["action_mask"], dtype=bool)
                behave = np.array([rng.choice(np.flatnonzero(mask[k]))
                                   for k in range(mask.shape[0])], dtype=np.int64)
            else:
                behave = label
            obs, r, term, trunc, info = env.step(behave)
            ep_rewards.append(float(r))
            ret += float(r); steps += 1
            if term or trunc:
                break
        g = 0.0
        ep_rets = [0.0] * len(ep_rewards)
        for t in range(len(ep_rewards) - 1, -1, -1):
            g = ep_rewards[t] + gamma * g
            ep_rets[t] = g
        ret_buf.extend(ep_rets)
        returns.append(ret)
    stats = {"episodes": len(returns), "steps": len(obs_buf),
             "moves": int(sum(move_buf)),
             "expert_return_mean": float(np.mean(returns)) if returns else 0.0,
             "expert_return_min": float(np.min(returns)) if returns else 0.0}
    logger.info("BC dataset: %(episodes)d episodes, %(steps)d steps (%(moves)d moves), "
                "expert return mean %(expert_return_mean).1f min %(expert_return_min).1f", stats)
    return (np.stack(obs_buf), np.stack(act_buf), stats,
            np.asarray(move_buf, dtype=bool), np.asarray(ret_buf, dtype=np.float32))


def pretrain(network, params, catalog, obs: np.ndarray, actions: np.ndarray,
             *, move_mask: np.ndarray | None = None, move_weight: float = 20.0,
             mc_returns: np.ndarray | None = None, vf_coef: float = 0.5,
             epochs: int = 10, batch_size: int = 1024, lr: float = 3e-4,
             seed: int = 0) -> Tuple[Any, Dict[str, Any]]:
    """Cross-entropy clone of the expert actions onto the policy heads.

    The value head is untouched (PPO fits it); invalid/padding levels are
    masked to -1e9 before the softmax so no probability mass leaks there.
    """
    import jax
    import jax.numpy as jnp
    import optax

    valid = jnp.asarray(np.asarray(catalog.valid_mask, dtype=bool)
                        & ~np.isnan(np.asarray(catalog.values, dtype=float)))
    valid = valid.at[:, HOLD].set(True)  # hold is always a legal clone target
    opt = optax.adam(lr)
    opt_state = opt.init(params)

    # critic warm-start: fit the value head on the expert episodes'
    # discounted MC returns, scaled by their own std so the hand-off matches
    # the trainer's running-return normalizer (which is SEEDED from the
    # returned stats). A random-init critic at hand-off produces garbage
    # advantages that erase the clone within a few updates.
    ret_std = 1.0
    vt = None
    if mc_returns is not None and mc_returns.size == obs.shape[0]:
        ret_std = float(max(np.std(mc_returns), 1e-3))
        vt = mc_returns / ret_std

    w = np.ones(obs.shape[0], dtype=np.float32)
    if move_mask is not None and move_mask.any():
        # the decision boundary lives in the rare MOVE samples:
        # upweight them so the boundary is fit sharply, not smoothed over
        w[np.asarray(move_mask, dtype=bool)] = float(move_weight)
    w = w / w.mean()

    def loss_fn(p, ob, ac, wt, vtgt):
        out = network.apply(p, ob, train=True)
        logits = jnp.where(valid[None, :, :], out.logits, -1e9)
        logp = jax.nn.log_softmax(logits, axis=-1)
        picked = jnp.take_along_axis(logp, ac[:, :, None], axis=-1)[..., 0]
        ce = -jnp.mean(wt[:, None] * picked)
        vloss = 0.5 * jnp.mean((out.value.squeeze(-1) - vtgt) ** 2) if vtgt is not None else jnp.zeros(())
        acc = jnp.mean((jnp.argmax(logits, axis=-1) == ac).astype(jnp.float32))
        return ce + vf_coef * vloss, (ce, acc, vloss)

    @jax.jit
    def step(p, s, ob, ac, wt, vtgt):
        (_, (ce, acc, vloss)), grads = jax.value_and_grad(loss_fn, has_aux=True)(p, ob, ac, wt, vtgt)
        updates, s = opt.update(grads, s, p)
        return optax.apply_updates(p, updates), s, ce, acc, vloss

    rng = np.random.default_rng(seed)
    n = obs.shape[0]
    ce = acc = vloss = 0.0
    for ep in range(epochs):
        order = rng.permutation(n)
        for i in range(0, n, batch_size):
            idx = order[i:i + batch_size]
            params, opt_state, ce, acc, vloss = step(
                params, opt_state, jnp.asarray(obs[idx]), jnp.asarray(actions[idx]),
                jnp.asarray(w[idx]),
                jnp.asarray(vt[idx]) if vt is not None else None)
        logger.info("BC epoch %d/%d: ce %.4f acc %.3f vloss %.4f",
                    ep + 1, epochs, float(ce), float(acc), float(vloss))
    ret_stats = None
    if mc_returns is not None and mc_returns.size:
        ret_stats = {"count": int(mc_returns.size), "mean": float(np.mean(mc_returns)),
                     "std": ret_std}
    return params, {"final_ce": float(ce), "final_acc": float(acc),
                    "final_vloss": float(vloss),
                    "epochs": epochs, "n_samples": int(n), "ret_stats": ret_stats}
