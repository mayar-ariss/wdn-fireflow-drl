"""Build the actor-critic network from a YAML ``network`` block.

``build_actor_critic_md`` is the single constructor the trainer and the
evaluator share, so a checkpoint is always reloaded through the exact module
tree it was trained with. ``network.type`` selects the trunk::

    mlp        -> rl.networks.MLPTrunk(trunk_hidden)
    gnn / graph_gnn
               -> rl.gnn.HEAGNNTrunk built from <spec_dir>/graph_spec.json and
                  observation_map.json (junction segments become node features;
                  segments listing pumps/valves become features of their edges
                  and of each actuator's policy head; the graph_spec critical_mask
                  nodes are read out individually and, with every non-junction
                  segment, concatenated to the pooled embedding)
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import jax.numpy as jnp
import numpy as np

from rl.gnn import HEAGNNTrunk
from rl.networks import ActorCriticMD, MLPTrunk

logger = logging.getLogger(__name__)

_GNN_ALIASES = {"gnn": "graph_gnn", "graph_gnn": "graph_gnn"}


def normalize_network_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Fill every network parameter with its default.

    Accepts either a full training config (with a ``network`` key) or the
    ``network`` block itself. Config aliases: ``gnn`` -> ``graph_gnn``,
    ``gnn_layers`` -> ``message_passing_steps``, ``gnn_skip`` -> ``residual``,
    ``hidden_sizes`` -> ``trunk_hidden``.
    """
    net_cfg = cfg.get("network", cfg)
    net_type = str(net_cfg.get("type", "mlp")).lower()
    net_type = _GNN_ALIASES.get(net_type, net_type)
    # Refuse retired options rather than silently train the default.
    if (str(net_cfg.get("activation", "relu")).lower() != "relu" or net_cfg.get("layer_norm")
            or not net_cfg.get("use_node_attr", True)):
        raise ValueError("network: activation other than relu, layer_norm: true and "
                         "use_node_attr: false are retired")

    hidden_sizes = net_cfg.get("hidden_sizes")
    return {
        "type": net_type,
        "trunk_hidden": list(net_cfg.get("trunk_hidden", hidden_sizes or [256, 256])),
        "actor_hidden": list(net_cfg.get("actor_hidden", [])),
        "critic_hidden": list(net_cfg.get("critic_hidden", [])),
        "critic_obs_compress_dim": int(net_cfg.get("critic_obs_compress_dim", 64)),
        "use_embedding_norm": bool(net_cfg.get("use_embedding_norm", True)),
        "use_critic_skip": bool(net_cfg.get("use_critic_skip", True)),
        # --- graph trunk ---
        "graph_spec_path": net_cfg.get("graph_spec_path"),
        "obs_map_path": net_cfg.get("obs_map_path"),
        "node_feature_segments": list(
            net_cfg.get("node_feature_segments", ["junction_service", "junction_fire_request"])
        ),
        "gnn_hidden": int(net_cfg.get("gnn_hidden", 64)),
        "message_passing_steps": int(net_cfg.get("message_passing_steps", net_cfg.get("gnn_layers", 3))),
        "pool": str(net_cfg.get("pool", "mean")),
        "use_edge_attr": bool(net_cfg.get("use_edge_attr", True)),
        "residual": bool(net_cfg.get("residual", net_cfg.get("gnn_skip", True))),
    }


#: Every key :func:`normalize_network_config` reads; any other `network:` key
#: does nothing (e.g. `gnn_type`, `global_readout`, `n_heads`).
_KNOWN_NETWORK_KEYS = frozenset({
    "type", "trunk_hidden", "hidden_sizes", "actor_hidden", "critic_hidden",
    "activation", "layer_norm", "critic_obs_compress_dim", "use_embedding_norm",
    "use_critic_skip", "graph_spec_path", "obs_map_path", "node_feature_segments",
    "gnn_hidden", "message_passing_steps", "gnn_layers", "pool", "use_edge_attr",
    "use_node_attr", "residual", "gnn_skip",
})


def describe_network_config(cfg: Dict[str, Any]) -> str:
    """One line naming what the config resolves to, plus any key that does nothing.

    Log this at startup: a config that silently resolves to another
    architecture trains fine, so no telemetry would catch it.
    """
    net_cfg = cfg.get("network", cfg)
    r = normalize_network_config(cfg)
    unknown = sorted(set(net_cfg) - _KNOWN_NETWORK_KEYS)
    core = (f"type={r['type']} trunk={r['trunk_hidden']} actor={r['actor_hidden']} "
            f"critic={r['critic_hidden']}")
    if r["type"] == "graph_gnn":
        # sum_agg is the only message-passing scheme
        core += (f" | GNN gnn_type=sum_agg steps={r['message_passing_steps']} "
                 f"hidden={r['gnn_hidden']} pool={r['pool']} residual={r['residual']}")
        if str(net_cfg.get("type", "")).lower() == "gnn":
            core += f" (declared type={net_cfg.get('type')!r} -> graph_gnn)"
    if unknown:
        core += f" | KEYS THAT DO NOTHING: {unknown}"
    return core


# =============================================================================
# Graph spec / observation map plumbing for the GNN trunk
# =============================================================================


def graph_spec_file(spec_dir: Path | str) -> Path:
    """The ``graph_spec.json`` a spec folder uses, as an absolute path.

    The graph is kept once per network in ``specs/``; a track subfolder
    (``specs/continuous``) uses its parent's.
    """
    d = Path(__file__).resolve().parents[1] / Path(spec_dir)  # absolute stays absolute
    return d / "graph_spec.json" if (d / "graph_spec.json").exists() else d.parent / "graph_spec.json"


def graph_spec_used(network_cfg: Dict[str, Any], spec_dir: Path | str) -> Path:
    """The ``graph_spec.json`` a GNN built from ``network_cfg`` reads: the trainers
    copy it into the run dir, and the evaluator rebuilds from that copy."""
    p = network_cfg.get("graph_spec_path")
    return Path(__file__).resolve().parents[1] / p if p else graph_spec_file(spec_dir)


def _load_graph_payloads(cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    for key in ("graph_spec_path", "obs_map_path"):
        if not cfg.get(key):  # no default network to fall back on
            raise ValueError(f"graph_gnn trunk has no {key}: set network.{key} "
                             "or pass spec_dir to the actor-critic builder")
    root = Path(__file__).resolve().parents[1]  # `root / p` is `p` when p is absolute
    graph_path = root / Path(cfg["graph_spec_path"])
    obs_path = root / Path(cfg["obs_map_path"])
    if not graph_path.exists():
        raise FileNotFoundError(f"graph_spec.json not found: {graph_path}")
    if not obs_path.exists():
        raise FileNotFoundError(f"observation_map.json not found: {obs_path}")
    return json.loads(graph_path.read_text(encoding="utf-8")), json.loads(obs_path.read_text(encoding="utf-8"))


def _extract_graph_arrays(
    graph_spec: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, List[str]]:
    """``(senders, receivers, edge_attr, node_attr, node_ids)`` from a graph spec."""
    nodes = graph_spec.get("nodes", {})
    node_ids = list(nodes.get("node_ids", []))
    if not node_ids:
        raise ValueError("graph_spec.nodes.node_ids is empty")
    node_attr_raw = nodes.get("node_attr", [])
    node_attr = np.asarray(node_attr_raw, dtype=np.float32) if isinstance(node_attr_raw, list) and node_attr_raw else None

    edges = graph_spec.get("edges", {})
    senders = np.asarray(edges.get("senders", []), dtype=np.int32)
    receivers = np.asarray(edges.get("receivers", []), dtype=np.int32)
    if senders.size == 0 or receivers.size == 0:
        raise ValueError("graph_spec.edges missing senders/receivers")
    if senders.shape != receivers.shape:
        raise ValueError("graph_spec senders/receivers length mismatch")
    # JAX clamps an out-of-range gather and drops an out-of-range scatter, so a
    # bad (e.g. 1-based) edge index would run silently. The observation half of
    # this check is `validate_observation_contract`.
    n_nodes = len(node_ids)
    for name, arr in (("senders", senders), ("receivers", receivers)):
        if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= n_nodes):
            raise ValueError(
                f"graph_spec.edges.{name} indexes outside the node set: range "
                f"[{int(arr.min())}, {int(arr.max())}] against {n_nodes} nodes. "
                "JAX would clamp/drop these silently -- check for a 1-based edge "
                "index or a graph_spec built for a different model.")
    edge_attr_raw = edges.get("edge_attr", [])
    edge_attr = np.asarray(edge_attr_raw, dtype=np.float32) if isinstance(edge_attr_raw, list) and edge_attr_raw else None
    return senders, receivers, edge_attr, node_attr, node_ids


def _segment_slices(obs_map: Dict[str, Any], names: Sequence[str]) -> Tuple[List[int], List[int]]:
    """Start/length of the named observation segments (the per-node features)."""
    segments = obs_map.get("segments", [])
    if not isinstance(segments, list):
        raise ValueError("observation_map.json segments must be a list")
    starts, lengths = [], []
    for name in names:
        seg = next((s for s in segments if s.get("name") == name), None)
        if seg is None:
            raise ValueError(f"observation_map.json missing segment '{name}'")
        starts.append(int(seg.get("start", 0)))
        lengths.append(int(seg.get("length", 0)))
    return starts, lengths


def _global_segment_slices(obs_map: Dict[str, Any], exclude_names: Sequence[str]) -> Tuple[List[int], List[int]]:
    """Start/length of every segment NOT used as node features (tanks, time, actuators)."""
    segs = [s for s in obs_map.get("segments", []) if s.get("name", "") not in exclude_names]
    return [int(s.get("start", 0)) for s in segs], [int(s.get("length", 0)) for s in segs]


def _link_obs_index(obs_map: Dict[str, Any], link_ids: Sequence[str], known: set) -> np.ndarray | None:
    """``(len(link_ids), C)`` obs index of each link's own observations: one column
    per segment that lists pumps/valves (speeds, settings, statuses, ...), -1 where
    the link is not in it (pipes). None when no segment lists them."""
    cols = []
    for seg in obs_map.get("segments", []):
        ids = (seg.get("meta") or {}).get("ids") or []
        if ids and set(ids) <= known:
            pos = {lid: int(seg["start"]) + i for i, lid in enumerate(ids)}
            cols.append([pos.get(lid, -1) for lid in link_ids])
    return np.asarray(cols, dtype=np.int32).T if cols else None


def _actuator_nodes(graph_spec: Dict[str, Any], actuator_ids: Sequence[str]) -> np.ndarray:
    """``(K, 2)`` end junctions (upstream, downstream) of each actuator, in action order."""
    ends = graph_spec["edges"]["actuator_ends"]
    nodes = []
    for a in actuator_ids:
        if a not in ends:
            raise ValueError(f"actuator {a!r} is not a pump or valve of graph_spec; "
                             "re-run scripts/data/export_graph_spec.py on this network")
        i, j = ends[a]
        if i < 0 and j < 0:
            raise ValueError(f"actuator {a!r} touches no junction of the graph")
        nodes.append((i if i >= 0 else j, j if j >= 0 else i))  # a pump off a reservoir reads its junction twice
    return np.asarray(nodes, dtype=np.int32)


def _assert_segment_alignment(
    obs_map: Dict[str, Any], names: Sequence[str], lengths: Sequence[int], node_ids: List[str]
) -> None:
    """Every node-feature segment must have one entry per graph node, in graph order."""
    segments = obs_map.get("segments", [])
    for name, length in zip(names, lengths):
        if length != len(node_ids):
            raise ValueError(f"segment '{name}' length {length} does not match graph nodes {len(node_ids)}")
    for name in names:
        seg = next((s for s in segments if s.get("name") == name), None)
        meta = seg.get("meta", {}) if seg else {}
        ids = meta.get("ids") if isinstance(meta, dict) else None
        if isinstance(ids, list) and list(ids) != list(node_ids):
            raise ValueError(f"segment '{name}' ids do not match graph node_ids")


# =============================================================================
# Trunk and actor-critic factories
# =============================================================================


def build_trunk(cfg: Dict[str, Any], actuator_ids: Sequence[str] | None = None):
    """Encoder trunk (``MLPTrunk`` or ``HEAGNNTrunk``) from a normalized network config.

    A GNN needs ``actuator_ids`` (action order) for its per-actuator output.
    """
    net_type = cfg["type"]
    if net_type == "mlp":
        return MLPTrunk(hidden_sizes=cfg["trunk_hidden"])
    if net_type != "graph_gnn":
        raise ValueError(f"Unknown network type '{net_type}'")

    graph_spec, obs_map = _load_graph_payloads(cfg)
    senders, receivers, edge_attr, node_attr, node_ids = _extract_graph_arrays(graph_spec)
    segment_names = list(cfg["node_feature_segments"])
    if not segment_names:
        raise ValueError("graph_gnn requires node_feature_segments to be non-empty")
    segment_starts, segment_lengths = _segment_slices(obs_map, segment_names)
    _assert_segment_alignment(obs_map, segment_names, segment_lengths, node_ids)
    pool = cfg["pool"]
    global_obs_starts, global_obs_lengths = _global_segment_slices(obs_map, segment_names)
    critical = graph_spec["nodes"].get("critical_mask")
    if not critical or len(critical) != len(node_ids):
        raise ValueError("graph_spec.nodes.critical_mask is missing or does not match node_ids; "
                         "re-run scripts/data/export_graph_spec.py")
    if "actuator_ends" not in graph_spec.get("edges", {}):
        raise ValueError("graph_spec.edges.actuator_ends is missing; re-run scripts/data/export_graph_spec.py")
    if actuator_ids is None:
        raise ValueError("a graph_gnn trunk needs the actuator ids, in action order")
    links = set(graph_spec["edges"]["actuator_ends"])
    edge_obs_index = _link_obs_index(obs_map, graph_spec["edges"].get("edge_ids", []), links)
    actuator_obs_index = _link_obs_index(obs_map, actuator_ids, links)

    return HEAGNNTrunk(
        segment_starts=segment_starts,
        segment_lengths=segment_lengths,
        n_nodes=len(node_ids),
        senders=jnp.asarray(senders),
        receivers=jnp.asarray(receivers),
        edge_attr=jnp.asarray(edge_attr) if edge_attr is not None else None,
        node_attr=jnp.asarray(node_attr) if node_attr is not None else None,
        global_obs_starts=tuple(global_obs_starts),
        global_obs_lengths=tuple(global_obs_lengths),
        gnn_hidden=int(cfg["gnn_hidden"]),
        message_passing_steps=int(cfg["message_passing_steps"]),
        residual=cfg["residual"],
        pool=pool,
        use_edge_attr=cfg["use_edge_attr"],
        readout_nodes=tuple(i for i, c in enumerate(critical) if c),
        edge_obs_index=jnp.asarray(edge_obs_index) if edge_obs_index is not None else None,
        actuator_nodes=jnp.asarray(_actuator_nodes(graph_spec, actuator_ids)),
        actuator_obs_index=jnp.asarray(actuator_obs_index) if actuator_obs_index is not None else None,
    )


def build_actor_critic_md(
    network_cfg: Dict[str, Any],
    *,
    n_actuators: int,
    max_levels: int,
    action_nvec: Sequence[int] | None,
    spec_dir: Path | None = None,
    actuator_ids: Sequence[str] | None = None,
) -> ActorCriticMD:
    """The multi-discrete actor-critic for a ``network`` config block.

    ``spec_dir`` supplies ``graph_spec.json`` / ``observation_map.json`` for GNN
    trunks when the config does not name them; a GNN also needs ``actuator_ids``.
    """
    net = dict(network_cfg)
    if spec_dir is not None and _GNN_ALIASES.get(str(net.get("type", "mlp")).lower()) == "graph_gnn":
        net.setdefault("graph_spec_path", str(graph_spec_file(spec_dir)))
        net.setdefault("obs_map_path", str(Path(spec_dir) / "observation_map.json"))
    cfg = normalize_network_config(net)
    trunk = build_trunk(cfg, actuator_ids)
    logger.info("Trunk: %s (config network.type=%r)", type(trunk).__name__, network_cfg.get("type"))
    return ActorCriticMD(
        encoder_fn=trunk,
        n_actuators=int(n_actuators),
        max_levels=int(max_levels),
        action_nvec=tuple(int(x) for x in action_nvec) if action_nvec is not None else None,
        actor_hidden=cfg["actor_hidden"],
        critic_hidden=cfg["critic_hidden"],
        critic_obs_compress_dim=cfg["critic_obs_compress_dim"],
        use_embedding_norm=cfg["use_embedding_norm"],
        use_critic_skip=cfg["use_critic_skip"],
        local_hidden=cfg["gnn_hidden"],
    )


def build_actor_critic_cont(
    network_cfg: Dict[str, Any],
    *,
    n_actions: int,
    spec_dir: Path | None = None,
    actuator_ids: Sequence[str] | None = None,
    init_log_std: float = -1.2,
    min_log_std: float = -1.9,
):
    """The continuous (Gaussian) actor-critic for a ``network`` config block.

    Same trunk construction as :func:`build_actor_critic_md`, with a Gaussian
    actor over ``n_actions`` rate-limited positions.
    """
    from rl.networks_cont import ActorCriticCont

    net = dict(network_cfg)
    if spec_dir is not None and _GNN_ALIASES.get(str(net.get("type", "mlp")).lower()) == "graph_gnn":
        net.setdefault("graph_spec_path", str(graph_spec_file(spec_dir)))
        net.setdefault("obs_map_path", str(Path(spec_dir) / "observation_map.json"))
    cfg = normalize_network_config(net)
    trunk = build_trunk(cfg, actuator_ids)
    logger.info("Trunk: %s (config network.type=%r), continuous actor over %d dims",
                type(trunk).__name__, network_cfg.get("type"), int(n_actions))
    return ActorCriticCont(
        encoder_fn=trunk,
        n_actions=int(n_actions),
        actor_hidden=cfg["actor_hidden"],
        critic_hidden=cfg["critic_hidden"],
        critic_obs_compress_dim=cfg["critic_obs_compress_dim"],
        use_embedding_norm=cfg["use_embedding_norm"],
        use_critic_skip=cfg["use_critic_skip"],
        init_log_std=float(init_log_std),
        min_log_std=float(min_log_std),
        local_hidden=cfg["gnn_hidden"],
    )
