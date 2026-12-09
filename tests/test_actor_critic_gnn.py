"""ActorCriticMD with the HEA-GNN encoder, and the shared model factory.

Fixtures ``dummy_graph_spec`` and ``dummy_obs_map`` come from ``tests/conftest.py``.
"""
from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import pytest

K, L = 5, 4


def _trunk(dummy_graph_spec, n_nodes=10, gnn_hidden=32):
    from rl.gnn import HEAGNNTrunk

    return HEAGNNTrunk(
        segment_starts=[0, n_nodes],
        segment_lengths=[n_nodes, n_nodes],
        n_nodes=n_nodes,
        senders=jnp.array(dummy_graph_spec["edges"]["senders"]),
        receivers=jnp.array(dummy_graph_spec["edges"]["receivers"]),
        edge_attr=jnp.array(dummy_graph_spec["edges"]["edge_attr"]),
        node_attr=jnp.array(dummy_graph_spec["nodes"]["node_attr"]),
        gnn_hidden=gnn_hidden,
        message_passing_steps=2,
    )


class TestActorCriticWithGNN:
    def test_gnn_trunk_output_shape(self, dummy_graph_spec, dummy_obs_map):
        trunk = _trunk(dummy_graph_spec)
        rng = jax.random.PRNGKey(42)
        obs = jax.random.normal(rng, (4, 20))
        params = trunk.init(rng, obs)
        assert trunk.apply(params, obs, train=False).shape == (4, 32)

    def test_readout_nodes_add_their_own_slots(self, dummy_graph_spec, dummy_obs_map):
        """Each readout node keeps its own slot, so a change at one of them is
        not averaged away by the pool."""
        trunk = _trunk(dummy_graph_spec).clone(readout_nodes=(0, 3))
        rng = jax.random.PRNGKey(42)
        obs = jax.random.normal(rng, (4, 20))
        params = trunk.init(rng, obs)
        out = trunk.apply(params, obs)
        assert out.shape == (4, 32 + 2 * trunk.readout_dim)
        moved = trunk.apply(params, obs.at[:, 10].add(5.0))  # fire request at node 0
        assert not jnp.allclose(out[:, 32:], moved[:, 32:])

    def test_factory_requires_the_critical_mask(self, tmp_path, dummy_graph_spec, dummy_obs_map):
        from rl.model_factory import build_actor_critic_md

        del dummy_graph_spec["nodes"]["critical_mask"]
        (tmp_path / "graph_spec.json").write_text(json.dumps(dummy_graph_spec))
        (tmp_path / "observation_map.json").write_text(json.dumps(dummy_obs_map))
        with pytest.raises(ValueError, match="critical_mask"):
            build_actor_critic_md({"type": "gnn"}, n_actuators=K, max_levels=L,
                                  action_nvec=None, spec_dir=tmp_path)

    def test_actor_critic_with_gnn(self, dummy_graph_spec, dummy_obs_map):
        from rl.networks import ActorCriticMD

        network = ActorCriticMD(encoder_fn=_trunk(dummy_graph_spec), n_actuators=K, max_levels=L)
        rng = jax.random.PRNGKey(42)
        obs = jax.random.normal(rng, (4, 20))
        params = network.init(rng, obs)
        out = network.apply(params, obs, train=False)
        assert out.logits.shape == (4, K, L)
        assert out.value.shape == (4, 1)

    def test_actor_critic_jittable(self, dummy_graph_spec, dummy_obs_map):
        from rl.networks import ActorCriticMD

        network = ActorCriticMD(encoder_fn=_trunk(dummy_graph_spec), n_actuators=K, max_levels=L)
        rng = jax.random.PRNGKey(42)
        obs = jax.random.normal(rng, (4, 20))
        params = network.init(rng, obs)
        out = jax.jit(lambda p, o: network.apply(p, o, train=False))(params, obs)
        assert jnp.all(jnp.isfinite(out.logits)) and jnp.all(jnp.isfinite(out.value))


class TestBuildActorCriticMD:
    def test_build_mlp_network(self):
        from rl.model_factory import build_actor_critic_md
        from rl.networks import MLPTrunk

        network = build_actor_critic_md({"type": "mlp", "trunk_hidden": [64, 64]},
                                        n_actuators=K, max_levels=L, action_nvec=[4, 4, 3, 2, 4])
        assert isinstance(network.encoder_fn, MLPTrunk)
        rng = jax.random.PRNGKey(42)
        obs = jax.random.normal(rng, (4, 50))
        out = network.apply(network.init(rng, obs), obs, train=False)
        assert out.logits.shape == (4, K, L) and out.value.shape == (4, 1)

    @pytest.mark.parametrize("retired", [{"activation": "tanh"}, {"layer_norm": True}, {"use_node_attr": False}])
    def test_retired_network_options_are_refused(self, retired):
        """A config selecting a refused option must fail, not silently train relu
        without LayerNorm. The values the live configs spell out normalise."""
        from rl.model_factory import normalize_network_config

        with pytest.raises(ValueError, match="retired"):
            normalize_network_config({"type": "mlp", **retired})
        normalize_network_config({"type": "mlp", "activation": "ReLU", "layer_norm": False, "use_node_attr": True})

    @pytest.mark.parametrize("type_name", ["graph_gnn", "gnn"])
    def test_build_gnn_network_with_files(self, tmp_path, dummy_graph_spec, dummy_obs_map, type_name):
        from rl.gnn import HEAGNNTrunk
        from rl.model_factory import build_actor_critic_md

        (tmp_path / "graph_spec.json").write_text(json.dumps(dummy_graph_spec))
        (tmp_path / "observation_map.json").write_text(json.dumps(dummy_obs_map))
        network = build_actor_critic_md(
            {"type": type_name, "gnn_hidden": 32, "gnn_layers": 2, "gnn_type": "sum_agg", "gnn_skip": True},
            n_actuators=K, max_levels=L, action_nvec=None, spec_dir=tmp_path,
        )
        assert isinstance(network.encoder_fn, HEAGNNTrunk)
        assert network.encoder_fn.message_passing_steps == 2
        rng = jax.random.PRNGKey(42)
        obs = jax.random.normal(rng, (4, 20))
        out = network.apply(network.init(rng, obs), obs, train=False)
        assert out.logits.shape == (4, K, L) and out.value.shape == (4, 1)
