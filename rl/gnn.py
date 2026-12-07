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

        # Gather sender features
        send = node_feats[:, senders, :]  # (batch, n_edges, hidden_dim)

        # Concatenate edge attributes if available
        msg_in = send
        if self.use_edge_attr and edge_attr is not None and edge_attr.size > 0:
            eattr = jnp.broadcast_to(
                edge_attr[None, :, :],
                (batch_size, edge_attr.shape[0], edge_attr.shape[1]),
            )
            msg_in = jnp.concatenate([send, eattr], axis=-1)

        # Message transformation
        msg = nn.Dense(self.hidden_dim, name="msg")(msg_in)
        msg = nn.relu(msg)

        # Aggregate messages at receivers (sum aggregation)
        agg = jnp.zeros((batch_size, n_nodes, self.hidden_dim), dtype=node_feats.dtype)
        agg = agg.at[:, receivers, :].add(msg)

        # Update node features
        upd_in = jnp.concatenate([node_feats, agg], axis=-1)
        updated = nn.Dense(self.hidden_dim, name="upd")(upd_in)

        # Residual connection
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
        Pooling → concatenate the non-junction observation segments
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
            Pooled graph embedding concatenated with the global observation
            features (batch, gnn_hidden + global feature count).
        """
        # Extract dynamic node features from observation
        node_feats = []
        for start, length in zip(self.segment_starts, self.segment_lengths):
            node_feats.append(obs[:, start : start + length])
        x = jnp.stack(node_feats, axis=-1)  # (batch, n_nodes, n_dynamic_feats)

        # Concatenate static node features if available
        if self.node_attr is not None and self.node_attr.size > 0:
            batch_size = x.shape[0]
            static_feats = jnp.broadcast_to(
                self.node_attr[None, :, :],
                (batch_size, self.node_attr.shape[0], self.node_attr.shape[1]),
            )
            x = jnp.concatenate([x, static_feats], axis=-1)

        # Initial node encoding
        h = nn.Dense(self.gnn_hidden, name="node_enc")(x)
        h = nn.relu(h)

        # Message passing layers
        for step in range(int(self.message_passing_steps)):
            layer = SumAggMessagePassingLayer(
                hidden_dim=self.gnn_hidden,
                residual=self.residual,
                use_edge_attr=self.use_edge_attr,
                name=f"sum_agg_layer_{step}",
            )
            h = layer(h, self.senders, self.receivers, self.edge_attr, self.n_nodes)

        # Global pooling
        if self.pool == "mean":
            pooled = jnp.mean(h, axis=1)
        elif self.pool == "sum":
            pooled = jnp.sum(h, axis=1)
        elif self.pool == "max":
            pooled = jnp.max(h, axis=1)
        else:
            raise ValueError(f"pool must be 'mean', 'sum', or 'max', got '{self.pool}'")

        # Concatenate global observation features (non-junction segments)
        # This gives GNN the same global context as the MLP (tanks, time, actuators)
        if self.global_obs_starts and len(self.global_obs_starts) > 0:
            global_feats = []
            for start, length in zip(self.global_obs_starts, self.global_obs_lengths):
                global_feats.append(obs[:, start : start + length])
            global_obs = jnp.concatenate(global_feats, axis=-1)
            pooled = jnp.concatenate([pooled, global_obs], axis=-1)

        return pooled
