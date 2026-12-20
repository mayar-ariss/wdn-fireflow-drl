"""Tests for GAE computation.

These tests verify GAE produces correct advantages using hand-computed values.
Each test case has documented expected values to catch off-by-one errors
in the backwards iteration.
"""
import numpy as np
import pytest

from rl.buffer import compute_gae


class TestGAEBasic:
    """Basic GAE computation tests."""

    @pytest.mark.parametrize("done, expected_delta", [
        (0.0, 1.0 + 0.99 * 0.6 - 0.5),  # episode continues: bootstraps from last_value
        (1.0, 1.0 + 0 - 0.5),           # episode ends: last_value ignored
    ])
    def test_single_step(self, done, expected_delta):
        """T=1, n_envs=1, reward=1.0, value=0.5, last_value=0.6 (gamma=0.99, lambda=0.95):
        advantage = delta (no recursion), return = advantage + value."""
        rewards = np.array([[1.0]], dtype=np.float32)
        values = np.array([[0.5]], dtype=np.float32)
        dones = np.array([[done]], dtype=np.float32)
        last_value = np.array([0.6], dtype=np.float32)

        advantages, returns = compute_gae(rewards, values, dones, last_value, gamma=0.99, gae_lambda=0.95)

        assert np.isclose(advantages[0, 0], expected_delta, atol=1e-5)
        assert np.isclose(returns[0, 0], expected_delta + 0.5, atol=1e-5)


class TestGAEEpisodeBoundary:
    """Tests for correct episode boundary handling."""

    def test_multiple_terminals(self):
        """Multiple episode boundaries in one rollout.

        Setup:
            - T=5, n_envs=1
            - dones=[0, 1, 0, 1, 0]  <-- Episodes end at steps 1 and 3

        Each terminal resets the GAE trace.
        """
        rewards = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]], dtype=np.float32)
        values = np.array([[0.5], [1.0], [1.5], [2.0], [2.5]], dtype=np.float32)
        dones = np.array([[0.0], [1.0], [0.0], [1.0], [0.0]], dtype=np.float32)
        last_value = np.array([3.0], dtype=np.float32)

        advantages, returns = compute_gae(rewards, values, dones, last_value, gamma=0.99, gae_lambda=0.95)

        # Step 4: new episode, bootstraps from last_value
        delta_4 = 5.0 + 0.99 * 3.0 - 2.5
        A_4 = delta_4
        assert np.isclose(advantages[4, 0], A_4, atol=1e-4)

        # Step 3: terminal, no bootstrap
        delta_3 = 4.0 + 0 - 2.0
        A_3 = delta_3
        assert np.isclose(advantages[3, 0], A_3, atol=1e-4)

        # Step 2: new episode, bootstraps from step 3's value
        delta_2 = 3.0 + 0.99 * 2.0 - 1.5
        A_2 = delta_2 + 0.99 * 0.95 * A_3
        assert np.isclose(advantages[2, 0], A_2, atol=1e-4)

        # Step 1: terminal, no bootstrap
        delta_1 = 2.0 + 0 - 1.0
        A_1 = delta_1
        assert np.isclose(advantages[1, 0], A_1, atol=1e-4)

        # Step 0: bootstraps from step 1's value
        delta_0 = 1.0 + 0.99 * 1.0 - 0.5
        A_0 = delta_0 + 0.99 * 0.95 * A_1
        assert np.isclose(advantages[0, 0], A_0, atol=1e-4)


class TestGAELambdaExtremes:
    """Tests for lambda=0 (TD(0)) and lambda=1 (Monte Carlo)."""

    rewards = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    values = np.array([[0.5], [1.0], [1.5]], dtype=np.float32)
    dones = np.array([[0.0], [0.0], [0.0]], dtype=np.float32)
    last_value = np.array([2.0], dtype=np.float32)

    def test_lambda_zero_is_td_zero(self):
        """When lambda=0, GAE reduces to TD(0) advantages.

        A_t = delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
        """
        advantages, _ = compute_gae(self.rewards, self.values, self.dones, self.last_value,
                                    gamma=0.99, gae_lambda=0.0)

        # Each advantage is just the TD error, no trace
        delta_0 = 1.0 + 0.99 * 1.0 - 0.5
        delta_1 = 2.0 + 0.99 * 1.5 - 1.0
        delta_2 = 3.0 + 0.99 * 2.0 - 1.5

        assert np.isclose(advantages[0, 0], delta_0, atol=1e-4)
        assert np.isclose(advantages[1, 0], delta_1, atol=1e-4)
        assert np.isclose(advantages[2, 0], delta_2, atol=1e-4)

    def test_lambda_one_is_monte_carlo(self):
        """When lambda=1, the return is the discounted reward sum, bootstrapped
        from last_value after the final step: G_t = r_t + gamma * G_{t+1}.
        """
        _, returns = compute_gae(self.rewards, self.values, self.dones, self.last_value,
                                 gamma=0.99, gae_lambda=1.0)

        G_2 = 3.0 + 0.99 * 2.0
        G_1 = 2.0 + 0.99 * G_2
        G_0 = 1.0 + 0.99 * G_1
        assert np.allclose(returns[:, 0], [G_0, G_1, G_2], atol=1e-4)


class TestGAEVectorized:
    """Tests for multiple parallel environments."""

    def test_two_envs_independent(self):
        """Two environments with different trajectories.

        Env 0: no terminal
        Env 1: terminal at step 1
        """
        rewards = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        values = np.array([[0.5, 0.5], [1.0, 1.0], [1.5, 1.5]], dtype=np.float32)
        dones = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float32)
        last_value = np.array([2.0, 2.0], dtype=np.float32)

        advantages, _ = compute_gae(rewards, values, dones, last_value, gamma=0.99, gae_lambda=0.95)

        # Env 0: no terminal, full trace
        delta_2_e0 = 5.0 + 0.99 * 2.0 - 1.5
        A_2_e0 = delta_2_e0
        delta_1_e0 = 3.0 + 0.99 * 1.5 - 1.0
        A_1_e0 = delta_1_e0 + 0.99 * 0.95 * A_2_e0
        delta_0_e0 = 1.0 + 0.99 * 1.0 - 0.5
        A_0_e0 = delta_0_e0 + 0.99 * 0.95 * A_1_e0

        assert np.isclose(advantages[2, 0], A_2_e0, atol=1e-4)
        assert np.isclose(advantages[1, 0], A_1_e0, atol=1e-4)
        assert np.isclose(advantages[0, 0], A_0_e0, atol=1e-4)

        # Env 1: terminal at step 1, trace resets
        delta_2_e1 = 6.0 + 0.99 * 2.0 - 1.5
        A_2_e1 = delta_2_e1
        delta_1_e1 = 4.0 + 0 - 1.0  # Terminal!
        A_1_e1 = delta_1_e1
        delta_0_e1 = 2.0 + 0.99 * 1.0 - 0.5
        A_0_e1 = delta_0_e1 + 0.99 * 0.95 * A_1_e1

        assert np.isclose(advantages[2, 1], A_2_e1, atol=1e-4)
        assert np.isclose(advantages[1, 1], A_1_e1, atol=1e-4)
        assert np.isclose(advantages[0, 1], A_0_e1, atol=1e-4)
