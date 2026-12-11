"""ActorCriticMD with the HEA-GNN encoder, and the shared model factory.

Fixtures ``dummy_graph_spec`` and ``dummy_obs_map`` come from ``tests/conftest.py``.
"""
from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

K, L = 5, 4
SPECS = "data/networks/morganfield/specs"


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
        embedding, local = trunk.apply(params, obs, train=False)
        assert embedding.shape == (4, 2 * 32) and local is None  # mean pool + attention pool

    def test_readout_nodes_add_their_own_slots(self, dummy_graph_spec, dummy_obs_map):
        """Each readout node keeps its own slot, so a change at one of them is
        not averaged away by the pool."""
        trunk = _trunk(dummy_graph_spec).clone(readout_nodes=(0, 3))
        rng = jax.random.PRNGKey(42)
        obs = jax.random.normal(rng, (4, 20))
        params = trunk.init(rng, obs)
        out = trunk.apply(params, obs)[0]
        assert out.shape == (4, 64 + 2 * trunk.readout_dim)
        moved = trunk.apply(params, obs.at[:, 10].add(5.0))[0]  # fire request at node 0
        assert not jnp.allclose(out[:, 64:], moved[:, 64:])

    def test_attention_pool_finds_a_fire_far_from_every_readout_node(self):
        """On a 60-junction chain read out at junction 0, a fire at junction 40 is
        out of the readout's reach and 1/60 of the mean; once the score weighs the
        fire request, the attention slot carries that junction."""
        from flax.core import unfreeze

        from rl.gnn import HEAGNNTrunk

        n, H = 60, 16
        chain = np.arange(n - 1)
        trunk = HEAGNNTrunk(
            segment_starts=[0, n], segment_lengths=[n, n], n_nodes=n,
            senders=jnp.asarray(np.r_[chain, chain + 1]), receivers=jnp.asarray(np.r_[chain + 1, chain]),
            edge_attr=None, node_attr=jnp.linspace(0, 1, n)[:, None],
            gnn_hidden=H, message_passing_steps=2, readout_nodes=(0,))
        obs = jnp.zeros((1, 2 * n))
        params = unfreeze(trunk.init(jax.random.PRNGKey(0), obs))
        params["params"]["attn"]["kernel"] = jnp.zeros_like(params["params"]["attn"]["kernel"]).at[1, 0].set(50.0)
        d = jnp.abs(trunk.apply(params, obs.at[0, n + 40].set(1.0))[0] - trunk.apply(params, obs)[0])[0]
        mean_d, attn_d, readout_d = d[:H].max(), d[H:2 * H].max(), d[2 * H:].max()
        assert readout_d == 0.0
        assert attn_d > 5 * mean_d

    def test_actuator_state_reaches_the_messages(self, tmp_path, dummy_graph_spec, dummy_obs_map):
        """A valve's status is no junction's feature, so only its edge carries it
        into the junction embeddings (the pools)."""
        from rl.model_factory import build_trunk, normalize_network_config

        valves = [f"L{i}" for i, row in enumerate(dummy_graph_spec["edges"]["edge_attr"]) if row[5]]
        dummy_obs_map["segments"].append({"name": "valve_status", "start": 20, "length": 2,
                                          "meta": {"ids": valves}})
        dummy_obs_map["obs_dim"] = 22
        (tmp_path / "graph_spec.json").write_text(json.dumps(dummy_graph_spec))
        (tmp_path / "observation_map.json").write_text(json.dumps(dummy_obs_map))
        trunk = build_trunk(normalize_network_config(
            {"type": "gnn", "gnn_hidden": 32, "graph_spec_path": str(tmp_path / "graph_spec.json"),
             "obs_map_path": str(tmp_path / "observation_map.json")}),
            actuator_ids=list(dummy_graph_spec["edges"]["actuator_ends"]))
        obs = jax.random.normal(jax.random.PRNGKey(0), (4, 22))
        params = trunk.init(jax.random.PRNGKey(1), obs)
        (emb, local), (emb2, _) = trunk.apply(params, obs), trunk.apply(params, obs.at[:, 20].add(1.0))
        assert not jnp.allclose(emb[:, :64], emb2[:, :64])
        assert local.shape == (4, K, 2 * 32 + 2)  # end junctions + status + its has-status flag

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
            actuator_ids=list(dummy_graph_spec["edges"]["actuator_ends"]),
        )
        assert isinstance(network.encoder_fn, HEAGNNTrunk)
        assert network.encoder_fn.message_passing_steps == 2
        rng = jax.random.PRNGKey(42)
        obs = jax.random.normal(rng, (4, 20))
        out = network.apply(network.init(rng, obs), obs, train=False)
        assert out.logits.shape == (4, K, L) and out.value.shape == (4, 1)

    def test_actuators_share_the_policy_head(self, tmp_path, dummy_graph_spec, dummy_obs_map):
        """The GNN's policy head is one set of weights applied per actuator: its
        parameter shapes do not depend on how many actuators there are."""
        from rl.model_factory import build_actor_critic_md

        (tmp_path / "graph_spec.json").write_text(json.dumps(dummy_graph_spec))
        (tmp_path / "observation_map.json").write_text(json.dumps(dummy_obs_map))
        ids = list(dummy_graph_spec["edges"]["actuator_ends"])
        obs = jnp.zeros((1, 20))
        shapes = []
        for k in (K, 2):
            net = build_actor_critic_md({"type": "gnn", "gnn_hidden": 32}, n_actuators=k, max_levels=L,
                                        action_nvec=None, spec_dir=tmp_path, actuator_ids=ids[:k])
            params = net.init(jax.random.PRNGKey(0), obs)
            assert net.apply(params, obs).logits.shape == (1, k, L)
            shapes.append(jax.tree_util.tree_map(jnp.shape, params))
        assert shapes[0] == shapes[1]


@pytest.mark.parametrize("track", ["multi_discrete", "continuous"])
def test_gnn_builds_on_the_shipped_network(track):
    """Both tracks' GNN on morganfield's specs: every pump and valve edge carries its
    observations, and the policy reads every actuator."""
    from rl.model_factory import build_actor_critic_cont, build_actor_critic_md

    spec_dir = f"{SPECS}/continuous" if track == "continuous" else SPECS
    obs_dim = json.loads(open(f"{spec_dir}/observation_map.json").read())["obs_dim"]
    if track == "continuous":
        spec = json.loads(open(f"{spec_dir}/action_spec_cont.json").read())
        net = build_actor_critic_cont({"type": "gnn"}, n_actions=len(spec["actuator_ids"]),
                                      spec_dir=spec_dir, actuator_ids=spec["actuator_ids"])
    else:
        cat = json.loads(open(f"{SPECS}/multi_discrete/action_catalog_md.json").read())
        net = build_actor_critic_md({"type": "gnn"}, n_actuators=cat["n_actuators"], max_levels=cat["max_levels"],
                                    action_nvec=cat["action_nvec"], spec_dir=spec_dir,
                                    actuator_ids=cat["actuator_ids"])
    linked = (np.asarray(net.encoder_fn.edge_obs_index) >= 0).any(axis=1)
    assert linked.sum() == 2 * (5 + 7)  # 5 pumps and 7 PRVs, both directions
    obs = jnp.zeros((2, obs_dim))
    out = net.apply(net.init(jax.random.PRNGKey(0), obs), obs)
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(out))
