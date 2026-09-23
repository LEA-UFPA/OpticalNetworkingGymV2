from __future__ import annotations

import numpy as np
import pytest

from optical_networking_gym_v2 import build_scenario, TopologyModel
from optical_networking_gym_v2.defaults import resolve_topology
from optical_networking_gym_v2.jax import (
    VectorizedJaxEnv,
    first_fit_policy,
    random_valid_policy,
    topology_to_jax_params,
)


def test_vectorized_env_shapes():
    config = build_scenario("ring4_quickstart")
    topology = TopologyModel.from_file(resolve_topology(config.topology_id), k_paths=config.k_paths)
    params = topology_to_jax_params(topology, config)

    num_envs = 8
    vec_env = VectorizedJaxEnv(params, num_envs=num_envs)
    obs, info = vec_env.reset(seed=123)

    assert obs.shape == (num_envs, 71)
    assert info["mask"].shape == (num_envs, params.total_actions)
    assert info["steps_completed"].shape == (num_envs,)


def test_vectorized_step_and_autoreset():
    config = build_scenario("ring4_quickstart")
    topology = TopologyModel.from_file(resolve_topology(config.topology_id), k_paths=config.k_paths)
    params = topology_to_jax_params(topology, config)

    num_envs = 4
    vec_env = VectorizedJaxEnv(params, num_envs=num_envs, auto_reset=True)
    obs, info = vec_env.reset(seed=42)

    for step_idx in range(12):  # ring4 episode length is 8
        actions = first_fit_policy(info["mask"])
        obs, rewards, term, trunc, info = vec_env.step(actions)

        assert obs.shape == (num_envs, 71)
        assert rewards.shape == (num_envs,)
        assert term.shape == (num_envs,)
        assert trunc.shape == (num_envs,)
        assert info["status_code"].shape == (num_envs,)

    # Because auto_reset is True, environments never crash when finishing an episode
    assert np.all(info["steps_completed"] <= params.episode_length)


def test_first_fit_policy_logic():
    # Construct synthetic masks
    total_actions = 10
    mask = np.zeros((3, total_actions), dtype=np.uint8)
    mask[0, 2] = 1  # env 0: action 2 is valid
    mask[0, 5] = 1
    mask[0, -1] = 1

    mask[1, 0] = 1  # env 1: action 0 is valid
    mask[1, -1] = 1

    mask[2, -1] = 1  # env 2: only reject is valid

    chosen = first_fit_policy(mask)
    chosen_np = np.asarray(chosen)

    assert chosen_np[0] == 2
    assert chosen_np[1] == 0
    assert chosen_np[2] == 9  # reject action
