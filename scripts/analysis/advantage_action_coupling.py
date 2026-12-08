"""Does the advantage carry ACTION information, or only episode length?

    python scripts/analysis/advantage_action_coupling.py --run <run_name>

THE CLAIM UNDER TEST: THE ADVANTAGE DOES NOT REFLECT WHAT THE ACTION DID. It
would explain three symptoms together:

  * a larger learning rate produces a decaying transient and no reliable
    outcome change,
  * the Gaussian's log_std stays FROZEN, far above its floor,
  * gains are survival conversion, medians sit at zero, and return variance is
    explained mostly by episode length.

This script measures the coupling instead of inferring it.

WHY log_std IS THE CLEAN TEST. For a diagonal Gaussian policy,

    d log pi / d log_std_k = z_k^2 - 1,      z_k = (a_k - mu_k) / sigma_k

so the policy-gradient signal on log_std is exactly

    g_k = E[ A * (z_k^2 - 1) ].

Under the sampling distribution E[z^2] = 1, so g is zero UNLESS the advantage
correlates with how far the sampled action fell from the mean. A frozen sigma is
therefore not a separate defect: it is a direct readout of the advantage-action
coupling, and this script computes the expectation and its standard error rather
than reading the parameter's drift.

THE CONTROL THAT MAKES IT INTERPRETABLE. A near-zero coupling is only damning if
the advantage is carrying something ELSE. So the same rollout also reports the
correlation between the advantage and the number of steps remaining in the
episode. If action coupling is ~0 while length coupling is large, the advantage
is a survival predictor rather than an action critic, and no learning-rate or
entropy change addresses that.

Everything is computed from ONE checkpoint on freshly collected rollouts, so it
needs no retraining and perturbs nothing on disk.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _corr(a, b):
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True,
                    help="run directory name under runs/morganfield/")
    ap.add_argument("--checkpoint", default="final.pkl")
    ap.add_argument("--rollout-steps", type=int, default=512)
    ap.add_argument("--num-envs", type=int, default=8)
    a = ap.parse_args(argv)

    import jax
    import jax.numpy as jnp

    from rl.buffer import compute_gae
    from rl.model_factory import build_actor_critic_cont
    from scripts.common import load_config
    from scripts.train_ppo_cont import (_warm_start_bias, continuous_action_spec_path,
                                        continuous_spec_dir)
    from wds.envs.continuous import ContinuousActionSpec, make_continuous_env
    from wds.envs.vector_env import VectorEnv
    from wds.scenarios.library import load_scenarios

    run_dir = _ROOT / "runs" / "morganfield" / a.run
    cfg = load_config(run_dir / "config.yaml")
    spec_dir = continuous_spec_dir(cfg)
    action_spec = ContinuousActionSpec.from_json(continuous_action_spec_path(cfg))
    obs_map = json.loads((spec_dir / "observation_map.json").read_text(encoding="utf-8"))
    obs_dim = int(obs_map["obs_dim"])

    net = build_actor_critic_cont(
        cfg.get("network", {}), n_actions=action_spec.n, spec_dir=spec_dir,
        init_log_std=float(cfg.get("ppo", {}).get("init_log_std", -1.2)),
        min_log_std=float(cfg.get("ppo", {}).get("min_log_std", -1.9)),
        mean_init_bias=_warm_start_bias(cfg, action_spec))
    params = pickle.load(open(run_dir / "checkpoints" / a.checkpoint, "rb"))["params"]
    apply_fn = jax.jit(lambda p, o: net.apply(p, o, train=False))

    scen = load_scenarios(_ROOT / "data" / "networks" / "morganfield" / "scenarios" / "train")
    specs = [s.to_dict(include_hash=True) for s in scen[:400]]

    envs = [make_continuous_env(cfg, observation_map=obs_map, spec=action_spec)
            for _ in range(a.num_envs)]
    cursor = 0
    obs = []
    for e in envs:
        o, _ = e.reset(options={"scenario": specs[cursor % len(specs)]}); cursor += 1
        obs.append(o)
    obs = np.asarray(obs, dtype=np.float32)

    T, N, K = a.rollout_steps, a.num_envs, action_spec.n
    A_act = np.zeros((T, N, K), np.float32)
    A_mu = np.zeros((T, N, K), np.float32)
    A_ls = np.zeros((T, N, K), np.float32)
    R = np.zeros((T, N), np.float32)
    V = np.zeros((T, N), np.float32)
    D = np.zeros((T, N), np.float32)
    steps_in_ep = np.zeros((T, N), np.float32)
    ep_len = np.zeros(N, np.float32)

    rng = jax.random.PRNGKey(0)
    print(f"collecting {T} x {N} = {T * N} transitions from {a.run}/{a.checkpoint} ...")
    for t in range(T):
        out = apply_fn(params, jnp.asarray(obs))
        mu = np.asarray(out.mean); ls = np.asarray(out.log_std); v = np.asarray(out.value).squeeze(-1)
        rng, k = jax.random.split(rng)
        noise = np.asarray(jax.random.normal(k, mu.shape))
        act = mu + np.exp(ls) * noise
        A_mu[t], A_ls[t], A_act[t], V[t] = mu, np.broadcast_to(ls, mu.shape), act, v
        steps_in_ep[t] = ep_len
        for i, e in enumerate(envs):
            o, r, term, trunc, _ = e.step(np.clip(act[i], -1.0, 1.0).astype(np.float32))
            R[t, i] = r; D[t, i] = float(term or trunc); ep_len[i] += 1
            if term or trunc:
                o, _ = e.reset(options={"scenario": specs[cursor % len(specs)]}); cursor += 1
                ep_len[i] = 0.0
            obs[i] = o
    last_v = np.asarray(apply_fn(params, jnp.asarray(obs)).value).squeeze(-1)
    for e in envs:
        e.close()

    ppo = cfg.get("ppo", {}); lrn = cfg.get("learner", {})
    adv, _ = compute_gae(R, V, D, last_v, float(lrn.get("gamma", 0.997)),
                         float(ppo.get("gae_lambda", 0.95)))

    z = (A_act - A_mu) / np.exp(A_ls)
    zc = (z ** 2 - 1.0)                     # the log_std gradient carrier
    dev = np.linalg.norm(A_act - A_mu, axis=-1)          # |a - mu|
    advn = (adv - adv.mean()) / (adv.std() + 1e-8)       # PPO normalises per batch

    print(f"\nADVANTAGE-ACTION COUPLING   ({a.run}, {T * N} transitions)\n")
    g = advn[..., None] * zc
    gm = g.reshape(-1, K).mean(0)
    gse = g.reshape(-1, K).std(0) / np.sqrt(T * N)
    print("  the log_std gradient  g_k = E[A * (z_k^2 - 1)]  per action dimension")
    ids = action_spec.actuator_ids
    for k in range(K):
        sig = abs(gm[k]) > 2 * gse[k]
        print(f"    {ids[k]:14s} {gm[k]:+9.4f}  +-{gse[k]:7.4f}  {'significant' if sig else ''}")
    print(f"    {'|mean| over dims':14s} {np.abs(gm).mean():9.4f}")

    print(f"\n  corr(advantage, |a - mu|)              : {_corr(advn, dev):+.4f}")
    print(f"  corr(advantage, sum_k (z_k^2 - 1))     : {_corr(advn, zc.sum(-1)):+.4f}")
    print(f"\n  CONTROL -- what the advantage DOES track:")
    print(f"  corr(advantage, steps so far in episode): {_corr(advn, steps_in_ep):+.4f}")
    print(f"  corr(advantage, value estimate)         : {_corr(advn, V):+.4f}")
    print(f"  corr(advantage, immediate reward)       : {_corr(advn, R):+.4f}")
    print(f"\n  advantage sd {adv.std():.3f}   reward sd {R.std():.3f}   value sd {V.std():.3f}")

    out = _ROOT / "results" / f"advantage_coupling_{a.run}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "run": a.run, "checkpoint": a.checkpoint, "transitions": int(T * N),
        "log_std_grad_per_dim": {ids[k]: float(gm[k]) for k in range(K)},
        "log_std_grad_se": {ids[k]: float(gse[k]) for k in range(K)},
        "corr_adv_dev": _corr(advn, dev),
        "corr_adv_zsq": _corr(advn, zc.sum(-1)),
        "corr_adv_steps": _corr(advn, steps_in_ep),
        "corr_adv_value": _corr(advn, V),
        "corr_adv_reward": _corr(advn, R)}, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
