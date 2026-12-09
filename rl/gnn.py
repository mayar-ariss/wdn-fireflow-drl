"""Graph Neural Network trunk for water distribution network control.

``HEAGNNTrunk`` is a sum-aggregation message-passing GNN with residual
connections (``SumAggMessagePassingLayer``) and a pooled readout.

Despite the ``HEA`` in its name, the trunk has no edge-type attention layer
and no critical-node readout: it is this sum-aggregation GNN only.
"""

from __future__ import annotations

from typing import Sequence

from flax import linen as nn
import jax.numpy as jnp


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
            edge_attr: Edge features (n_edges, edge_dim) or None.
            n_nodes: Number of nodes in graph.

        Returns:
            Updated node features (batch, n_nodes, hidden_dim).
        """
        batch_size = node_feats.shape[0]

        send = node_feats[:, senders, :]  # (batch, n_edges, hidden_dim)

        msg_in = send
        if self.use_edge_attr and edge_attr is not None and edge_attr.size > 0:
            eattr = jnp.broadcast_to(
                edge_attr[None, :, :],
                (batch_size, edge_attr.shape[0], edge_attr.shape[1]),
            )
            msg_in = jnp.concatenate([send, eattr], axis=-1)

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
        Flat obs → Extract per-junction features (+ static node attributes)
            ↓
        Node encoder → message_passing_steps x SumAggMessagePassingLayer
            ↓
        Pooling + a per-node readout of ``readout_nodes``
            → concatenate the non-junction observation segments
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

    # GNN configuration
    gnn_hidden: int = 64
    message_passing_steps: int = 3

    # General options
    residual: bool = True
    pool: str = "mean"
    use_edge_attr: bool = True

    # Nodes read out individually next to the pool (graph_spec critical_mask):
    # a mean over ~300 nodes washes out a fire at 1-3 of them.
    readout_nodes: Sequence[int] = ()
    readout_dim: int = 8

    # Global observation features (non-junction segments concatenated to pooled output)
    global_obs_starts: Sequence[int] = ()
    global_obs_lengths: Sequence[int] = ()

    @nn.compact
    def __call__(self, obs: jnp.ndarray, *, train: bool = False) -> jnp.ndarray:
        """Forward pass through the GNN trunk.

        Args:
            obs: Flat observation vector (batch, obs_dim).
            train: Unused (no train-time behaviour; kept for the encoder call signature).

        Returns:
            Pooled graph embedding, the readout nodes' embeddings and the global
            observation features (batch, gnn_hidden + readout_dim *
            len(readout_nodes) + global feature count).
        """
        node_feats = []
        for start, length in zip(self.segment_starts, self.segment_lengths):
            node_feats.append(obs[:, start : start + length])
        x = jnp.stack(node_feats, axis=-1)  # (batch, n_nodes, n_dynamic_feats)

        if self.node_attr is not None and self.node_attr.size > 0:
            batch_size = x.shape[0]
            static_feats = jnp.broadcast_to(
                self.node_attr[None, :, :],
                (batch_size, self.node_attr.shape[0], self.node_attr.shape[1]),
            )
            x = jnp.concatenate([x, static_feats], axis=-1)

        h = nn.Dense(self.gnn_hidden, name="node_enc")(x)
        h = nn.relu(h)

        for step in range(int(self.message_passing_steps)):
            layer = SumAggMessagePassingLayer(
                hidden_dim=self.gnn_hidden,
                residual=self.residual,
                use_edge_attr=self.use_edge_attr,
                name=f"sum_agg_layer_{step}",
            )
            h = layer(h, self.senders, self.receivers, self.edge_attr, self.n_nodes)

        if self.pool == "mean":
            pooled = jnp.mean(h, axis=1)
        elif self.pool == "sum":
            pooled = jnp.sum(h, axis=1)
        elif self.pool == "max":
            pooled = jnp.max(h, axis=1)
        else:
            raise ValueError(f"pool must be 'mean', 'sum', or 'max', got '{self.pool}'")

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

        return pooled
