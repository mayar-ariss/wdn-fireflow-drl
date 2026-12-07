"""Subprocess vector environment with the Gymnasium vector API shape.

One :class:`WDSEnv` per worker process (EPANET is not thread-safe). No
autoreset: the trainer resets finished envs itself through
:meth:`VectorEnv.reset_subset` so it can hand each one its next scenario
deterministically.

::

    env = VectorEnv(functools.partial(make_env, cfg), num_envs=16, base_seed=123)
    obs, infos = env.reset(options=[{"scenario": s} for s in specs])
    obs, rewards, terminated, truncated, infos = env.step(actions)   # actions: (N, K)
    masks = stack_action_masks(infos)
"""
from __future__ import annotations

import multiprocessing as mp
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np


def _worker(pipe, make_env_fn: Callable[[], Any], *, seed: int | None) -> None:
    env = make_env_fn()
    pending_seed = seed  # applied to the first UNSEEDED, scenario-less reset only
    try:
        while True:
            cmd, payload = pipe.recv()
            if cmd == "reset":
                reset_seed, options = payload
                if options is None and reset_seed is None:
                    reset_seed, pending_seed = pending_seed, None
                elif options is not None:
                    pending_seed = None
                pipe.send(env.reset(seed=reset_seed, options=options))
            elif cmd == "step":
                pipe.send(env.step(payload))
            elif cmd == "close":
                env.close()
                pipe.close()
                break
            else:
                raise ValueError(f"unknown command '{cmd}'")
    except EOFError:
        pipe.close()


class VectorEnv:
    def __init__(
        self,
        make_env_fn: Callable[[], Any],
        num_envs: int,
        *,
        base_seed: int | None = None,
        start_method: str = "spawn",
    ):
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")
        self.num_envs = int(num_envs)
        ctx = mp.get_context(start_method)
        self._pipes = []
        self._procs = []
        for idx in range(self.num_envs):
            parent, child = ctx.Pipe()
            seed = None if base_seed is None else int(base_seed) + idx
            proc = ctx.Process(target=_worker, args=(child, make_env_fn), kwargs={"seed": seed}, daemon=True)
            proc.start()
            self._pipes.append(parent)
            self._procs.append(proc)

    # ------------------------------------------------------------------ API
    def reset(
        self, *, seed: int | None = None, options: Dict[str, Any] | Sequence[Dict[str, Any] | None] | None = None
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Reset every env. ``options`` may be one dict (broadcast) or one per env."""
        return self.reset_subset(range(self.num_envs), options, seed=seed)

    def reset_subset(
        self,
        indices: Sequence[int],
        options: Dict[str, Any] | Sequence[Dict[str, Any] | None] | None = None,
        *,
        seed: int | None = None,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Reset only ``indices``; returns their stacked obs and infos in that order."""
        indices = [int(i) for i in indices]
        if not indices:
            raise ValueError("indices must be non-empty")
        if options is None or isinstance(options, dict):
            per_env = [options] * len(indices)
        else:
            per_env = list(options)
            if len(per_env) != len(indices):
                raise ValueError("options must have one entry per reset env")
        for j, idx in enumerate(indices):
            env_seed = None if seed is None else int(seed) + idx
            self._pipes[idx].send(("reset", (env_seed, per_env[j])))
        results = [self._pipes[idx].recv() for idx in indices]
        obs, infos = zip(*results)
        return np.stack(obs), list(infos)

    def step(self, actions: np.ndarray):
        if len(actions) != self.num_envs:
            raise ValueError("actions length must match num_envs")
        for pipe, action in zip(self._pipes, actions):
            pipe.send(("step", np.asarray(action)))
        results = [pipe.recv() for pipe in self._pipes]
        obs, reward, terminated, truncated, infos = zip(*results)
        return (
            np.stack(obs),
            np.asarray(reward, dtype=np.float32),
            np.asarray(terminated, dtype=np.bool_),
            np.asarray(truncated, dtype=np.bool_),
            list(infos),
        )

    def close(self) -> None:
        for pipe in self._pipes:
            try:
                pipe.send(("close", None))
            except OSError:
                pass
        for proc in self._procs:
            proc.join(timeout=1.0)

    def __enter__(self) -> "VectorEnv":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
