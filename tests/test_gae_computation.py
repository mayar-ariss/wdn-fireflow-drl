"""Tests for GAE computation.

These tests verify GAE produces correct advantages using hand-computed values.
Each test case has documented expected values to catch off-by-one errors
in the backwards iteration.
"""
import numpy as np

from rl.buffer import compute_gae


class TestGAEBasic:
    """Basic GAE computation tests."""

    def test_single_step_no_terminal(self):
        """Single step, episode continues.

        Setup:
            - T=1, n_envs=1
            - reward=1.0, value=0.5, done=False
            - last_value=0.6

        Expected (gamma=0.99, lambda=0.95):
            delta = r + gamma * V' - V = 1.0 + 0.99 * 0.6 - 0.5 = 1.094
            advantage = delta = 1.094 (single step, no recursion)
            return = advantage + value = 1.094 + 0.5 = 1.594
        """
        rewards = np.array([[1.0]], dtype=np.float32)
        values = np.array([[0.5]], dtype=np.float32)
        dones = np.array([[0.0]], dtype=np.float32)
        last_value = np.array([0.6], dtype=np.float32)

        advantages, returns = compute_gae(rewards, values, dones, last_value, gamma=0.99, gae_lambda=0.95)

        expected_delta = 1.0 + 0.99 * 0.6 - 0.5
        assert np.isclose(advantages[0, 0], expected_delta, atol=1e-5)
        assert np.isclose(returns[0, 0], expected_delta + 0.5, atol=1e-5)

    def test_single_step_terminal(self):
        """Single step, episode ends.

        Setup:
            - T=1, n_envs=1
            - reward=1.0, value=0.5, done=True
            - last_value=0.6 (should be ignored due to done=True)

        Expected (gamma=0.99, lambda=0.95):
            delta = r + gamma * 0 - V = 1.0 + 0 - 0.5 = 0.5
            advantage = delta = 0.5
            return = 0.5 + 0.5 = 1.0
        """
        rewards = np.array([[1.0]], dtype=np.float32)
        values = np.array([[0.5]], dtype=np.float32)
        dones = np.array([[1.0]], dtype=np.float32)  # Terminal!
        last_value = np.array([0.6], dtype=np.float32)

        advantages, returns = compute_gae(rewards, values, dones, last_value, gamma=0.99, gae_lambda=0.95)

        expected_delta = 1.0 + 0 - 0.5  # No bootstrap due to done
        assert np.isclose(advantages[0, 0], expected_delta, atol=1e-5)
        assert np.isclose(returns[0, 0], expected_delta + 0.5, atol=1e-5)


class TestGAEMultiStep:
    """Multi-step GAE tests with hand-computed values."""

    def test_three_steps_no_terminal(self):
        """Three steps, no episode boundary.

        Setup:
            - T=3, n_envs=1
            - rewards=[1.0, 2.0, 3.0], values=[0.5, 1.0, 1.5]
            - dones=[0, 0, 0], last_value=2.0
            - gamma=0.99, lambda=0.95

        Hand computation (backwards):
            Step 2: delta_2 = 3.0 + 0.99 * 2.0 - 1.5 = 3.48
                    A_2 = delta_2 = 3.48
            Step 1: delta_1 = 2.0 + 0.99 * 1.5 - 1.0 = 2.485
                    A_1 = delta_1 + 0.99 * 0.95 * A_2
                        = 2.485 + 0.9405 * 3.48 = 5.75894
            Step 0: delta_0 = 1.0 + 0.99 * 1.0 - 0.5 = 1.49
                    A_0 = delta_0 + 0.99 * 0.95 * A_1
                        = 1.49 + 0.9405 * 5.75894 = 6.90603
        """
        rewards = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
        values = np.array([[0.5], [1.0], [1.5]], dtype=np.float32)
        dones = np.array([[0.0], [0.0], [0.0]], dtype=np.float32)
        last_value = np.array([2.0], dtype=np.float32)

        advantages, returns = compute_gae(rewards, values, dones, last_value, gamma=0.99, gae_lambda=0.95)

        # Hand-computed values
        delta_2 = 3.0 + 0.99 * 2.0 - 1.5
        A_2 = delta_2

        delta_1 = 2.0 + 0.99 * 1.5 - 1.0
        A_1 = delta_1 + 0.99 * 0.95 * A_2

        delta_0 = 1.0 + 0.99 * 1.0 - 0.5
        A_0 = delta_0 + 0.99 * 0.95 * A_1

        assert np.isclose(advantages[2, 0], A_2, atol=1e-4), f"A_2: {advantages[2, 0]} != {A_2}"
        assert np.isclose(advantages[1, 0], A_1, atol=1e-4), f"A_1: {advantages[1, 0]} != {A_1}"
        assert np.isclose(advantages[0, 0], A_0, atol=1e-4), f"A_0: {advantages[0, 0]} != {A_0}"

        # Returns = advantages + values
        assert np.isclose(returns[0, 0], A_0 + 0.5, atol=1e-4)
        assert np.isclose(returns[1, 0], A_1 + 1.0, atol=1e-4)
        assert np.isclose(returns[2, 0], A_2 + 1.5, atol=1e-4)


class TestGAEEpisodeBoundary:
    """Tests for correct episode boundary handling."""

    def test_mid_rollout_terminal(self):
        """Episode ends at step 1 of 3 (mid-rollout).

        This is the critical test for episode boundary handling.
        Step 1 is terminal, so:
        - Step 1's bootstrap should be 0 (not values[2] or last_value)
        - Step 2 starts a new episode, should bootstrap from last_value

        Setup:
            - T=3, n_envs=1
            - rewards=[1.0, 2.0, 3.0], values=[0.5, 1.0, 1.5]
            - dones=[0, 1, 0]  <-- Episode ends at step 1
            - last_value=2.0
            - gamma=0.99, lambda=0.95

        Hand computation (backwards):
            Step 2: (new episode, not terminal)
                    delta_2 = 3.0 + 0.99 * 2.0 - 1.5 = 3.48
                    A_2 = delta_2 = 3.48

            Step 1: (terminal!)
                    delta_1 = 2.0 + 0 - 1.0 = 1.0  (no bootstrap)
                    A_1 = delta_1 = 1.0  (GAE trace resets)

            Step 0: (normal, bootstraps from step 1)
                    delta_0 = 1.0 + 0.99 * 1.0 - 0.5 = 1.49
                    A_0 = delta_0 + 0.99 * 0.95 * A_1
                        = 1.49 + 0.9405 * 1.0 = 2.4305
        """
        rewards = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
        values = np.array([[0.5], [1.0], [1.5]], dtype=np.float32)
        dones = np.array([[0.0], [1.0], [0.0]], dtype=np.float32)  # Step 1 terminal
        last_value = np.array([2.0], dtype=np.float32)

        advantages, returns = compute_gae(rewards, values, dones, last_value, gamma=0.99, gae_lambda=0.95)

        # Step 2: new episode, normal bootstrap
        delta_2 = 3.0 + 0.99 * 2.0 - 1.5
        A_2 = delta_2
        assert np.isclose(advantages[2, 0], A_2, atol=1e-4), f"A_2: {advantages[2, 0]} != {A_2}"

        # Step 1: terminal, no bootstrap, GAE trace resets
        delta_1 = 2.0 + 0 - 1.0  # No bootstrap due to done=True
        A_1 = delta_1  # Trace resets (multiplied by next_non_terminal=0)
        assert np.isclose(advantages[1, 0], A_1, atol=1e-4), f"A_1: {advantages[1, 0]} != {A_1}"

        # Step 0: normal, bootstraps from step 1's value
        delta_0 = 1.0 + 0.99 * 1.0 - 0.5
        A_0 = delta_0 + 0.99 * 0.95 * A_1
        assert np.isclose(advantages[0, 0], A_0, atol=1e-4), f"A_0: {advantages[0, 0]} != {A_0}"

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

    def test_lambda_zero_is_td_zero(self):
        """When lambda=0, GAE reduces to TD(0) advantages.

        A_t = delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
        """
        rewards = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
        values = np.array([[0.5], [1.0], [1.5]], dtype=np.float32)
        dones = np.array([[0.0], [0.0], [0.0]], dtype=np.float32)
        last_value = np.array([2.0], dtype=np.float32)

        advantages, _ = compute_gae(rewards, values, dones, last_value, gamma=0.99, gae_lambda=0.0)

        # Each advantage is just the TD error, no trace
        delta_0 = 1.0 + 0.99 * 1.0 - 0.5
        delta_1 = 2.0 + 0.99 * 1.5 - 1.0
        delta_2 = 3.0 + 0.99 * 2.0 - 1.5

        assert np.isclose(advantages[0, 0], delta_0, atol=1e-4)
        assert np.isclose(advantages[1, 0], delta_1, atol=1e-4)
        assert np.isclose(advantages[2, 0], delta_2, atol=1e-4)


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
