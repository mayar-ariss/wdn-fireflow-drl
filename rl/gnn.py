"""Graph Neural Network trunk for water distribution network control.

``HEAGNNTrunk`` is a sum-aggregation message-passing GNN with residual
connections (``SumAggMessagePassingLayer``) over the junctions. Pumps and
valves carry their observed setting and status on their edges. The summary is
a pool, a learned attention pool, a per-node readout of the actuator- and
tank-side junctions, and the non-junction observation segments; next to it the
trunk returns each actuator's own features for a per-actuator policy head.

Despite the ``HEA`` in its name, the trunk has no edge-type attention layer.
"""

from __future__ import annotations

from typing import Sequence, Tuple

from flax import linen as nn
import jax.numpy as jnp


def gather_obs(obs: jnp.ndarray, index: jnp.ndarray) -> jnp.ndarray:
    """``obs[:, index]`` with 0 where ``index`` is -1: ``(B, D)`` -> ``(B, *index.shape)``."""
    return jnp.where(index >= 0, obs[:, jnp.maximum(index, 0)], 0.0)


# =============================================================================
# Sum Aggregation with Residual Connections
# =============================================================================


class SumAggMessagePassingLayer(nn.Module):
    """Sum-aggregation message passing layer with optional residual connection.

    Residual connections prevent over-smoothing in deeper networks.
    """

    hidden_dim: int
    residual: bool = True
    use_edge_attr: bool = True

    @nn.compact
    def __call__(
        self,
        node_feats: jnp.ndarray,
        senders: jnp.ndarray,
        receivers: jnp.ndarray,
        edge_attr: jnp.ndarray | None,
        n_nodes: int,
    ) -> jnp.ndarray:
        """Apply one message passing step.

        Args:
            node_feats: Node features (batch, n_nodes, hidden_dim).
            senders: Edge source indices (n_edges,).
            receivers: Edge target indices (n_edges,).
            edge_attr: Edge features (batch, n_edges, edge_dim) or None.
            n_nodes: Number of nodes in graph.

        Returns:
            Updated node features (batch, n_nodes, hidden_dim).
        """
        batch_size = node_feats.shape[0]

        msg_in = node_feats[:, senders, :]  # (batch, n_edges, hidden_dim)
        if self.use_edge_attr and edge_attr is not None:
            msg_in = jnp.concatenate([msg_in, edge_attr], axis=-1)

        msg = nn.Dense(self.hidden_dim, name="msg")(msg_in)
        msg = nn.relu(msg)

        agg = jnp.zeros((batch_size, n_nodes, self.hidden_dim), dtype=node_feats.dtype)
        agg = agg.at[:, receivers, :].add(msg)

        upd_in = jnp.concatenate([node_feats, agg], axis=-1)
        updated = nn.Dense(self.hidden_dim, name="upd")(upd_in)

        if self.residual and node_feats.shape[-1] == updated.shape[-1]:
            updated = updated + node_feats

        updated = nn.relu(updated)
        return updated


# =============================================================================
# HEA-GNN Trunk
# =============================================================================


class HEAGNNTrunk(nn.Module):
    """Sum-aggregation GNN trunk (see the module docstring for the name).

    Architecture:
        Flat obs → per-junction features (+ static node attributes),
                   per-edge features (+ pump/valve setting and status)
            ↓
        Node encoder → message_passing_steps x SumAggMessagePassingLayer
            ↓
        pool + attention pool + per-node readout of ``readout_nodes``
            + the non-junction observation segments            → embedding
        each actuator's two end junctions + its own observations → local
    """

    # Observation extraction
    segment_starts: Sequence[int]
    segment_lengths: Sequence[int]
    n_nodes: int

    # Graph structure
    senders: jnp.ndarray
    receivers: jnp.ndarray
    edge_attr: jnp.ndarray | None
    node_attr: jnp.ndarray | None = None
    # (n_edges, C) obs index of each edge's dynamic features (pump speed/status,
    # valve setting/status, ...), -1 where the edge has none (pipes)
    edge_obs_index: jnp.ndarray | None = None

    # GNN configuration
    gnn_hidden: int = 64
    message_passing_steps: int = 3

    # General options
    residual: bool = True
    pool: str = "mean"
    use_edge_attr: bool = True

    # Nodes read out individually next to the pools (graph_spec critical_mask:
    # the junctions at pumps, valves and tanks).
    readout_nodes: Sequence[int] = ()
    readout_dim: int = 8

    # Global observation features (non-junction segments concatenated to pooled output)
    global_obs_starts: Sequence[int] = ()
    global_obs_lengths: Sequence[int] = ()

    # Per-actuator features, in action order: (K, 2) end junctions and (K, C)
    # obs index of the actuator's own observations (-1 = none). None = no local output.
    actuator_nodes: jnp.ndarray | None = None
    actuator_obs_index: jnp.ndarray | None = None

    @nn.compact
    def __call__(self, obs: jnp.ndarray, *, train: bool = False
                 ) -> Tuple[jnp.ndarray, jnp.ndarray | None]:
        """Forward pass through the GNN trunk.

        Args:
            obs: Flat observation vector (batch, obs_dim).
            train: Unused (no train-time behaviour; kept for the encoder call signature).

        Returns:
            ``(embedding, local)``. ``embedding`` is the pool, the attention pool,
            the readout nodes' embeddings and the global observation features
            (batch, 2 * gnn_hidden + readout_dim * len(readout_nodes) + global
            feature count). ``local`` is each actuator's end-junction embeddings,
            its observations and a 0/1 flag per observation it has
            (batch, K, 2 * gnn_hidden + 2 * C), or None without ``actuator_nodes``.
        """
        batch_size = obs.shape[0]
        node_feats = []
        for start, length in zip(self.segment_starts, self.segment_lengths):
            node_feats.append(obs[:, start : start + length])
        x = jnp.stack(node_feats, axis=-1)  # (batch, n_nodes, n_dynamic_feats)

        if self.node_attr is not None and self.node_attr.size > 0:
            static_feats = jnp.broadcast_to(
                self.node_attr[None, :, :],
                (batch_size, self.node_attr.shape[0], self.node_attr.shape[1]),
            )
            x = jnp.concatenate([x, static_feats], axis=-1)

        edge_parts = []
        if self.edge_attr is not None and self.edge_attr.size > 0:
            edge_parts.append(jnp.broadcast_to(self.edge_attr[None], (batch_size, *self.edge_attr.shape)))
        if self.edge_obs_index is not None:
            # a closed valve or a stopped pump changes the messages it carries
            edge_parts.append(gather_obs(obs, self.edge_obs_index))
        edge_feats = jnp.concatenate(edge_parts, axis=-1) if edge_parts else None

        h = nn.Dense(self.gnn_hidden, name="node_enc")(x)
        h = nn.relu(h)

        for step in range(int(self.message_passing_steps)):
            layer = SumAggMessagePassingLayer(
                hidden_dim=self.gnn_hidden,
                residual=self.residual,
                use_edge_attr=self.use_edge_attr,
                name=f"sum_agg_layer_{step}",
            )
            h = layer(h, self.senders, self.receivers, edge_feats, self.n_nodes)

        if self.pool == "mean":
            pooled = jnp.mean(h, axis=1)
        elif self.pool == "sum":
            pooled = jnp.sum(h, axis=1)
        elif self.pool == "max":
            pooled = jnp.max(h, axis=1)
        else:
            raise ValueError(f"pool must be 'mean', 'sum', or 'max', got '{self.pool}'")

        # A mean over ~300 junctions washes out a fire at 1-3 of them, and 3 hops
        # reach few readout nodes: a learned score per junction lets the junctions
        # that matter carry the summary. The score also reads the junction's raw
        # inputs, so a fire request reaches it however far the layers smeared it.
        score = nn.Dense(1, name="attn")(jnp.concatenate([x, h], axis=-1))
        attn = jnp.sum(nn.softmax(score, axis=1) * h, axis=1)
        pooled = jnp.concatenate([pooled, attn], axis=-1)

        if self.readout_nodes:
            # one Dense shared across the readout nodes, so each keeps its own slot
            r = nn.relu(nn.Dense(self.readout_dim, name="readout")(h[:, jnp.asarray(self.readout_nodes)]))
            pooled = jnp.concatenate([pooled, r.reshape(r.shape[0], -1)], axis=-1)

        # gives the GNN the same global context as the MLP (tanks, time, actuators)
        if self.global_obs_starts and len(self.global_obs_starts) > 0:
            global_feats = []
            for start, length in zip(self.global_obs_starts, self.global_obs_lengths):
                global_feats.append(obs[:, start : start + length])
            global_obs = jnp.concatenate(global_feats, axis=-1)
            pooled = jnp.concatenate([pooled, global_obs], axis=-1)

        if self.actuator_nodes is None:
            return pooled, None
        ends = h[:, self.actuator_nodes]  # (batch, K, 2, hidden)
        local = [ends.reshape(batch_size, ends.shape[1], -1)]
        if self.actuator_obs_index is not None:
            local += [gather_obs(obs, self.actuator_obs_index),
                      jnp.broadcast_to((self.actuator_obs_index >= 0).astype(obs.dtype),
                                       (batch_size, *self.actuator_obs_index.shape))]
        return pooled, jnp.concatenate(local, axis=-1)
