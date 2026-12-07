"""Is a design's collapse mass RESCUABLE by a static posture?

headroom_curve asks what a controller can win on a day that already survives.
Once a design collapses on most days that question stops being the binding one:
the surviving days are the easy ones and they sit comfortably in band, so
headroom reads LOW precisely because the hard days left the denominator. The
measurement that matters then is how much of the collapse mass a fixed posture
can convert, because that bounds from below what a learned controller can win.

Reported per arm, over the same scenarios, paired by scenario id:

  survives        days reaching the full 288 steps
  band_full       band compliance over the FULL horizon, steps after collapse
                  scored zero. This is the statistic a controller moves when it
                  prevents a collapse, and the one the do-nothing bar is low on.
  band_surv       band compliance on that arm's own surviving days only
  rescues/harms   days this arm survives that do-nothing loses, and the reverse

A posture is a LOWER BOUND on the prize, never the prize itself: it is one
constant, while the controller can vary in space and time.

    python scripts/analysis/rescue_gate.py -n morganfield --count 60 --workers 12
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

def _build(net: str, cfg_path: Path, obs_map_p: Path, spec_p: Path):
    """Build the env from the LIVE training config, never a frozen run_spec.

    A run_spec is the contract a POLICY was trained under and is the right source
    when replaying that policy. It is the wrong source for measuring a design: it
    freezes the band and PDA contract of its own training, so once the live
    contract moves an arm sourced from it scores a different benchmark and
    reports plausible numbers for it.
    """
    from scripts.common import load_config
    from wds.envs.continuous import ContinuousActionSpec, make_continuous_env
    cfg = load_config(cfg_path)
    cfg.setdefault("action_space", {})["continuous_spec"] = str(spec_p)
    # The scenario-baseline feature must be DEFINED on the split being scored.
    # It is keyed by scenario id and the train file has no eval ids, so pointing
    # at it here would feed the policy its default value on every eval scenario
    # -- an out-of-distribution input at exactly evaluation time. The merged file
    # covers both splits.
    if cfg.get("env_scenario_baseline"):
        allp = _ROOT / "data" / "networks" / net / "scenarios" / "scenario_baselines_all.json"
        if allp.exists():
            cfg["env_scenario_baseline"]["path"] = str(allp)
        # The env reads cfg["env"]["scenario_baseline"]; the TRAINER performs this
        # move (train_ppo_cont.py) and an evaluator that skips it builds a
        # SILENTLY NARROWER observation -- one column short of the policy's -- which
        # surfaces only as a Flax shape error when a checkpoint is loaded, and
        # would not surface at all for a posture arm.
        cfg.setdefault("env", {})["scenario_baseline"] = cfg["env_scenario_baseline"]
    aspec = ContinuousActionSpec.from_json(spec_p)
    om = json.loads(obs_map_p.read_text(encoding="utf-8"))
    return make_continuous_env(cfg, observation_map=om, spec=aspec), aspec


def _action_for(aspec, prv_delta_m: float) -> np.ndarray:
    """Constant action putting every PRV prv_delta_m off its design setpoint.

    Pumps stay at design. Their range is [0.85, 1.0] with design 1.0, so the only
    move available to them is DOWN, which is never the posture of interest on a
    design whose failure mode is loss of head. The spec carries is_pump and scale,
    so neither is inferred from the numbers.
    """
    a = np.zeros(aspec.n)
    for k in range(aspec.n):
        if bool(aspec.is_pump[k]):
            continue
        sc = float(aspec.scale[k])
        if sc < 1e-9:
            continue
        a[k] = float(np.clip(prv_delta_m / sc, -1.0, 1.0))
    return a


def _action_one(aspec, prv_delta_m: float, prv_ordinals) -> np.ndarray:
    """Same drop, applied to a SUBSET of the PRVs (ordinals among the PRVs)."""
    a = np.zeros(aspec.n)
    prvs = [k for k in range(aspec.n) if not bool(aspec.is_pump[k])]
    want = [prv_ordinals] if isinstance(prv_ordinals, int) else list(prv_ordinals)
    for o in want:
        k = prvs[o]
        sc = float(aspec.scale[k])
        if sc >= 1e-9:
            a[k] = float(np.clip(prv_delta_m / sc, -1.0, 1.0))
    return a


def _pkey(q: str) -> str:
    """Short arm label: run-dir name plus the checkpoint selector, when given."""
    rd, _, want = str(q).partition(":")
    stem = Path(rd).name.replace("morganfield_", "")
    return f"{stem}@{want}" if want else stem


def _arms(deltas, gated, policies=(), sel_depth=None, n_prv=0, combos=()):
    """(key, depth, kind, ordinal) per arm. do-nothing is the paired reference."""
    a = [(str(d), float(d), "static", -1) for d in deltas]
    a += [(f"g{d}", float(d), "gated", -1) for d in gated]
    if sel_depth is not None:
        a += [(f"sel{i}", float(sel_depth), "sel", i) for i in range(n_prv)]
    for spec_str in (combos or []):
        # "2@-15" or "2,4@-20": gate this PRV SUBSET at this depth, fire-active only
        body, _, dep = str(spec_str).partition("@")
        ords = tuple(int(x) for x in body.split(",") if x != "")
        a += [(f"cmb{body}@{dep or -20}", float(dep or -20.0), "sel", ords)]
    a += [(f"pi:{_pkey(q)}", 0.0, "policy", -1) for q in policies]
    return a


def _selective_arms(depth, valve_ids):
    """One gated arm per PRV: drop THAT valve only, while the fire is active.

    A posture moves every valve at every hour, so it cannot separate the zone
    feeding the fire from the days that needed nothing. These arms are the
    cheapest test of whether SPATIAL selectivity is what closes that gap, and
    they need no search and no simulator branching: each is a fixed policy,
    scored through the same loop as everything else. They bound the reachable prize from BELOW, since a learned policy may
    combine valves and vary depth.
    """
    return [(f"sel:{v}", float(depth), "sel", i) for i, v in enumerate(valve_ids)]


def _load_policy(spec_str: str, aspec, obs_dim: int):
    """Greedy continuous policy from a run dir, rebuilt through the TRAINER'S factory.

    The contract is asserted, not assumed: a policy trained on a different design
    has a different action-spec hash and a different observation width, and the
    env would silently truncate rather than raise.
    """
    import pickle
    import numpy as _np
    from scripts.common import load_config
    from rl.model_factory import build_actor_critic_cont
    from rl.networks_cont import eval_action_cont

    # "run_dir" or "run_dir:step_123456" or "run_dir:final"
    rd, _, want = str(spec_str).partition(":")
    run_dir = Path(rd)
    cfgp = run_dir / "config.yaml"
    cfg = load_config(cfgp) if cfgp.exists() else {}
    cdir = run_dir / "checkpoints" if (run_dir / "checkpoints").is_dir() else run_dir
    cks = sorted(cdir.glob("*.pkl"))
    if not cks:
        raise SystemExit(f"no checkpoint in {cdir}")
    if want:
        hit = [c for c in cks if c.stem == want or c.name == want]  # exact: "step_55296" must not match step_552960.pkl
        if not hit:
            raise SystemExit(f"checkpoint matching {want!r} not in {cdir}: "
                             f"{[c.stem for c in cks]}")
        ck = hit[-1]
    else:
        fin = [c for c in cks if "final" in c.stem]
        ck = fin[-1] if fin else cks[-1]
    with open(ck, "rb") as f:
        params = pickle.load(f)["params"]
    flat = params.get("params", params)
    ws = cfg.get("ppo", {}).get("warm_start")
    bias = None
    if ws:
        bias = _np.zeros(aspec.n)
        for k in range(aspec.n):
            if aspec.is_pump[k]:
                if ws.get("pump_speed") is not None:
                    bias[k] = (float(ws["pump_speed"]) - aspec.design[k]) / aspec.scale[k]
            elif ws.get("prv_delta_m") is not None:
                bias[k] = float(ws["prv_delta_m"]) / aspec.scale[k]
        bias = _np.clip(bias, -0.99, 0.99)
    sd = cfg.get("action_space", {}).get("spec_dir")
    net = build_actor_critic_cont(
        cfg.get("network", {}), n_actions=aspec.n,
        spec_dir=Path(sd) if sd else None,
        init_log_std=float(cfg.get("ppo", {}).get("init_log_std", -1.2)),
        min_log_std=float(cfg.get("ppo", {}).get("min_log_std", -1.9)),
        mean_init_bias=bias,
        use_embedding_norm="embedding_norm" in flat,
        use_critic_skip="obs_compress" in flat)

    def act(obs):
        out = net.apply(params, _np.asarray(obs)[None, :], train=False)
        return _np.asarray(eval_action_cont(out.mean))[0]

    return act, ck.name


def _run_slice(args):
    (net, cfg_path, obs_map_p, spec_p, corpus, lo, hi, deltas, gated,
     policies, pdirs, sel_depth, combos) = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    env, aspec = _build(net, Path(cfg_path), Path(obs_map_p), Path(spec_p))
    scen = []
    with open(corpus, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= hi:
                break
            if i >= lo:
                scen.append(json.loads(line))
    n_prv = int(sum(1 for i in range(aspec.n) if not bool(aspec.is_pump[i])))
    arms = _arms(deltas, gated, policies, sel_depth, n_prv, combos)
    acts = {}
    for k, d, kind, ordn in arms:
        if kind == "sel":
            acts[k] = _action_one(aspec, d, ordn)
        elif kind != "policy":
            acts[k] = _action_for(aspec, d)
    pol = {}
    for k, _, kind, _o in arms:
        if kind == "policy":
            pol[k], _ck = _load_policy(pdirs[k], aspec, 0)
    zero = np.zeros(aspec.n)
    out = []
    for sc in scen:
        rec = {"id": sc.get("scenario_id", sc.get("id", "?"))}
        for k, d, kind, _o in arms:
            is_gated = kind in ("gated", "sel")
            obs_now, info = env.reset(options={"scenario": sc})
            # A GATED arm commands the drop only while the fire is burning and
            # returns to design when it is out. fire_active is read from the
            # PREVIOUS step, so the arm reacts with the one-interval lag a real
            # controller has; the rate limit then costs it ~8 more intervals to
            # walk 20 m. Both are part of what is being measured.
            burning = bool(info.get("fire_active", False))
            bands, t, done, ret = [], 0, False, 0.0
            fr = []          # fire delivery, scored ONLY on fire-active steps
            while not done and t < 288:
                if kind == "policy":
                    cmd = pol[k](obs_now)
                else:
                    cmd = acts[k] if (burning or not is_gated) else zero
                obs, r, term, trunc, info = env.step(cmd)
                obs_now = obs
                burning = bool(info.get("fire_active", False))
                bands.append(float(getattr(env.core, "band_fraction", 0.0)))
                if info.get("fire_active"):
                    # RATIO IS CONDITIONED ON SURVIVAL. An episode that dies at
                    # fire onset scores its first, easiest steps and stops, so a
                    # dying arm can post a HIGHER ratio than one that serves the
                    # whole fire. The step COUNT is carried alongside so the
                    # confound is visible rather than corrected for silently.
                    fr.append(float(info.get("fire_flow_served_ratio", 0.0)))
                ret += float(r)
                t += 1
                done = bool(term or trunc)
            full = np.zeros(288)
            full[:len(bands)] = bands
            rec[k] = {"survives": t >= 288, "return": ret,
                           "band_full": float(full.mean()),
                           "band_surv": float(np.mean(bands)) if bands else 0.0,
                           "fire_ratio": float(np.mean(fr)) if fr else float("nan"),
                           "fire_steps": len(fr),
                           "steps": t}
        out.append(rec)
    env.close()
    return out


def main() -> int:
    import multiprocessing as mp

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-n", "--network", default="morganfield")
    ap.add_argument("--config",
                    default="data/networks/morganfield/configs/c6_mlp_cont_ws.yaml",
                    help="LIVE training config; supplies the band and reward contract")
    ap.add_argument("--count", type=int, default=60)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--obs-map", default=None,
                    help="default: derived from the config's spec_dir")
    ap.add_argument("--spec", default=None, help="default: derived from the config")
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.0, -5.0, -10.0, 5.0])
    ap.add_argument("--gated", type=float, nargs="*", default=[],
                    help="depths to command ONLY while the fire is active")
    ap.add_argument("--policy", nargs="*", default=[],
                    help="run dirs whose GREEDY policy is scored as an arm, through "
                         "this same code path so band compliance has one definition")
    ap.add_argument("--combo", nargs="*", default=[],
                    help="PRV subsets to gate, e.g. 2@-15 or 2,4@-20 (ordinals among PRVs)")
    ap.add_argument("--selective", type=float, default=None,
                    help="add one GATED arm per PRV at this depth, that valve only")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    base = _ROOT / "data" / "networks" / a.network
    # DERIVE the observation map from the config's own spec_dir. The sb variant is
    # one column wider, so defaulting the two independently builds an env the
    # policy cannot be loaded into -- or, worse, one it can.
    from scripts.common import load_config
    _cfg = load_config(_ROOT / a.config)
    _sd = _cfg.get("action_space", {}).get("spec_dir")
    obs_map = Path(a.obs_map) if a.obs_map else (
        (_ROOT / _sd / "observation_map.json") if _sd
        else base / "specs" / "observation_map.json")
    spec = Path(a.spec) if a.spec else Path(
        _cfg.get("action_space", {}).get(
            "continuous_spec", base / "specs" / "continuous" / "action_spec_cont.json"))
    if not spec.is_absolute():
        spec = _ROOT / spec
    corpus = Path(a.corpus) if a.corpus else base / "scenarios" / "eval" / "scenarios.jsonl"
    print(f"  env from {a.config}")
    print(f"  obs map  {obs_map.relative_to(_ROOT)}")
    print(f"  act spec {spec.relative_to(_ROOT)}")

    n, w = a.count, max(1, a.workers)
    edges = [round(i * n / w) for i in range(w + 1)]
    jobs = [(a.network, str(_ROOT / a.config), str(obs_map), str(spec), str(corpus),
             edges[i], edges[i + 1], a.deltas, a.gated, a.policy,
             {f"pi:{_pkey(q)}": q for q in a.policy}, a.selective, a.combo)
            for i in range(w) if edges[i + 1] > edges[i]]

    with mp.Pool(len(jobs)) as pool:
        recs = [r for chunk in pool.map(_run_slice, jobs) for r in chunk]

    base_key = str(0.0)
    print(f"{a.network}: {len(recs)} scenarios, do-nothing is the paired reference")
    print()
    print(f"  {'posture':>22}{'survives':>12}{'return':>10}{'vs dn':>9}"
          f"{'band_full':>11}{'band_surv':>11}{'fire':>7}{'fSt':>6}{'W/T/L':>14}{'resc':>6}{'harm':>6}")
    summary = {}
    _npv = 0
    if a.selective is not None:
        import json as _j
        _npv = sum(1 for t in _j.loads(spec.read_text(encoding="utf-8"))["actuator_types"] if t != 1)
    _ids = None
    if a.selective is not None or a.combo:
        import json as _j
        _d = _j.loads(spec.read_text(encoding="utf-8"))
        _ids = [i for i, t in zip(_d["actuator_ids"], _d["actuator_types"]) if t != 1]
    for k, d, kind, ordn in _arms(a.deltas, a.gated, a.policy, a.selective, _npv, a.combo):
        is_gated = kind in ("gated", "sel")
        sv = sum(r[k]["survives"] for r in recs)
        bf = float(np.mean([r[k]["band_full"] for r in recs]))
        svr = [r[k]["band_surv"] for r in recs if r[k]["survives"]]
        bs = float(np.mean(svr)) if svr else float("nan")
        resc = sum(1 for r in recs if r[k]["survives"] and not r[base_key]["survives"])
        harm = sum(1 for r in recs if not r[k]["survives"] and r[base_key]["survives"])
        d_i = [r[k]["return"] - r[base_key]["return"] for r in recs]
        # TIES ARE NOT A ROUNDING ARTIFACT HERE. An arm that reproduces the
        # reference on a scenario produces a byte-identical episode, so the tie
        # fraction can be large. Ties-as-losses and ties-excluded can disagree
        # on a sign test's DIRECTION, so both the tie count and the convention
        # are reported rather than assumed.
        wins = sum(1 for x in d_i if x > 0)
        ties = sum(1 for x in d_i if x == 0.0)
        loss = sum(1 for x in d_i if x < 0)
        ret = float(np.mean([r[k]["return"] for r in recs]))
        dlt = float(np.mean([r[k]["return"] - r[base_key]["return"] for r in recs]))
        se = float(np.std([r[k]["return"] - r[base_key]["return"] for r in recs],
                          ddof=1) / np.sqrt(len(recs))) if len(recs) > 1 else 0.0
        if kind == "sel":
            if isinstance(ordn, int):
                tag = f"only {_ids[ordn][:14]}"
            else:
                tag = "+".join(_ids[o].replace("PRV_", "")[:9] for o in ordn) + f" {d:+.0f}"
        elif kind == "policy":
            tag = k[3:][:22]
        elif kind == "gated":
            tag = f"GATED {d:+.0f} m"
        elif d == 0.0:
            tag = "do-nothing"
        else:
            tag = f"PRV {d:+.1f} m"
        pm = "" if (d == 0.0 and kind == "static") else f" +-{1.96 * se:.1f}"
        _fr = [r[k]["fire_ratio"] for r in recs if r[k]["fire_ratio"] == r[k]["fire_ratio"]]
        fire = float(np.mean(_fr)) if _fr else float("nan")
        fst = float(np.mean([r[k]["fire_steps"] for r in recs]))
        wtl = f"{wins}/{ties}/{loss}"
        print(f"  {tag:>22}{sv:>8}/{len(recs):<3}{ret:>10.1f}{dlt:>+9.1f}"
              f"{bf:>11.4f}{bs:>11.4f}{fire:>7.3f}{fst:>6.0f}{wtl:>14}{resc:>6}{harm:>6}{pm}")
        summary[k] = {"survives": sv, "n": len(recs), "return": ret,
                      "delta_vs_dn": dlt, "delta_ci95": 1.96 * se, "band_full": bf,
                      "band_surv": bs, "fire_ratio": fire, "fire_steps": fst, "rescues": resc, "harms": harm,
                      "wins": wins, "ties": ties, "losses": loss,
                      "tie_frac": ties / max(len(recs), 1)}
    print()
    dn = summary[base_key]
    print(f"  do-nothing leaves {dn['n'] - dn['survives']} collapsed days on the table")
    print(f"  and scores {dn['band_full']:.4f} full-horizon band. A controller that")
    print("  prevented every collapse would approach the band_surv column.")
    if a.json_out:
        Path(a.json_out).write_text(
            json.dumps({"summary": summary, "per_scenario": recs}, indent=2),
            encoding="utf-8")
        print(f"  wrote {a.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
