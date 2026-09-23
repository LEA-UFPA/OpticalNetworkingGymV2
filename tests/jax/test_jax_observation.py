from __future__ import annotations

import numpy as np
import pytest

from optical_networking_gym_v2 import make_env
from optical_networking_gym_v2.jax import (
    compute_action_mask,
    compute_observation,
    compute_observation_size,
    compute_path_free_matrix,
    compute_reach_valid_matrix,
    compute_resource_valid_matrix,
    topology_to_jax_params,
)
from optical_networking_gym_v2.network.topology import TopologyModel
from optical_networking_gym_v2.scenarios import build_scenario
from optical_networking_gym_v2.defaults import resolve_topology


def test_observation_size_computation():
    config = build_scenario("ring4_quickstart")
    topology = TopologyModel.from_file(resolve_topology(config.topology_id), k_paths=config.k_paths)
    params = topology_to_jax_params(topology, config)

    # ring4: 4 nodes, 4 links, 24 slots, 2 paths
    # size = 5 (req) + 4 (global) + 4 (links) + 2*5 (path metrics) + 2*24 (path slots) = 13 + 10 + 48 = 71
    size_enabled = compute_observation_size(params, enable_observation=True)
    assert size_enabled == 71

    size_disabled = compute_observation_size(params, enable_observation=False)
    assert size_disabled == 0


def test_observation_values_on_empty_network():
    env = make_env(scenario="ring4_quickstart", backend="jax", enable_observation=True)
    obs, info = env.reset(seed=10)

    assert obs.shape == (71,)
    assert not np.any(np.isnan(obs))
    assert not np.any(np.isinf(obs))

    # In empty network:
    # link_util features are indices 9:13 -> should be 0.0
    link_util = obs[9:13]
    np.testing.assert_allclose(link_util, 0.0)

    # free_slots_ratio is at index 8 -> should be 1.0
    free_ratio = obs[8]
    assert np.isclose(free_ratio, 1.0)


def test_observation_disabled_mode():
    env = make_env(scenario="ring4_quickstart", backend="jax", enable_observation=False)
    obs, info = env.reset(seed=10)

    assert obs.shape == (0,)
    assert env.observation_space.shape == (0,)

    obs2, reward, terminated, truncated, info2 = env.step(0)
    assert obs2.shape == (0,)


def test_path_free_matrix_and_resource_valid():
    config = build_scenario("ring4_quickstart")
    topology = TopologyModel.from_file(resolve_topology(config.topology_id), k_paths=config.k_paths)
    params = topology_to_jax_params(topology, config)

    occupancy = np.zeros((params.num_links, params.num_slots), dtype=np.int8)

    # Empty network: all slots on all paths should be free
    path_free, valid_paths = compute_path_free_matrix(occupancy, 0, 1, params)
    np.testing.assert_array_equal(np.asarray(path_free), 1)

    # Occupy slot 5 on link 0
    occupancy[0, 5] = 1
    path_free_occ, _ = compute_path_free_matrix(occupancy, 0, 1, params)
    path_free_np = np.asarray(path_free_occ)

    # Path 0 (link 0) should have slot 5 as occupied (0)
    assert path_free_np[0, 5] == 0
    # Other slots should still be free (1)
    assert path_free_np[0, 4] == 1
    assert path_free_np[0, 6] == 1


def test_reach_valid_matrix():
    config = build_scenario("ring4_quickstart")
    topology = TopologyModel.from_file(resolve_topology(config.topology_id), k_paths=config.k_paths)
    params = topology_to_jax_params(topology, config)

    reach_ok = compute_reach_valid_matrix(0, 1, params)
    reach_np = np.asarray(reach_ok)

    # Shape: (k_paths, modulations)
    assert reach_np.shape == (params.k_paths, params.modulations_to_consider)
    # BPSK (lowest SE, last index) has 100,000 km reach -> always True
    assert np.all(reach_np[:, -1] == True)
