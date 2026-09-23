from __future__ import annotations

import numpy as np
import pytest

from optical_networking_gym_v2 import build_scenario, TopologyModel
from optical_networking_gym_v2.defaults import resolve_topology
from optical_networking_gym_v2.jax import (
    compare_policies,
    first_fit_policy,
    random_valid_policy,
    run_load_sweep,
    simulate_batch,
    topology_to_jax_params,
)


def test_simulate_batch_basic():
    config = build_scenario("ring4_quickstart")
    topology = TopologyModel.from_file(resolve_topology(config.topology_id), k_paths=config.k_paths)
    params = topology_to_jax_params(topology, config)

    num_seeds = 4
    num_steps = 50

    final_state = simulate_batch(
        params=params,
        num_seeds=num_seeds,
        num_steps=num_steps,
        policy_fn=first_fit_policy,
        seed=42,
    )

    acc = np.asarray(final_state.accepted_count)
    res_blk = np.asarray(final_state.blocked_resources_count)
    qot_blk = np.asarray(final_state.blocked_qot_count)
    rej = np.asarray(final_state.rejected_by_agent_count)
    steps = np.asarray(final_state.steps_completed)

    assert acc.shape == (num_seeds,)
    assert np.all(steps == num_steps)
    assert np.all(acc + res_blk + qot_blk + rej == num_steps)


def test_run_load_sweep_monotonic_blocking():
    config = build_scenario("ring4_quickstart")
    topology = TopologyModel.from_file(resolve_topology(config.topology_id), k_paths=config.k_paths)
    params = topology_to_jax_params(topology, config)


    loads = [5.0, 15.0, 30.0]
    num_seeds = 6
    num_steps = 100

    result = run_load_sweep(
        params=params,
        loads=loads,
        num_seeds=num_seeds,
        num_steps=num_steps,
        policy_fn=first_fit_policy,
        base_seed=123,
        scenario_name="ring4-sweep-test",
    )


    assert result.loads.shape == (3,)
    assert result.mean_blocking.shape == (3,)
    assert result.total_steps == 3 * 6 * 100

    # Higher load should yield higher or equal blocking
    assert result.mean_blocking[2] > result.mean_blocking[0]


    table = result.summary_table()
    assert "ring4-sweep-test" in table
    assert "30.0" in table

    d = result.to_dict()
    assert d["scenario_name"] == "ring4-sweep-test"
    assert len(d["blocking_probabilities"]) == 3


def test_compare_policies():
    config = build_scenario("ring4_quickstart")
    topology = TopologyModel.from_file(resolve_topology(config.topology_id), k_paths=config.k_paths)
    params = topology_to_jax_params(topology, config)

    loads = [15.0, 30.0]
    policies = {
        "First-Fit": first_fit_policy,
        "Random": random_valid_policy,
    }

    results = compare_policies(
        params=params,
        loads=loads,
        policies=policies,
        num_seeds=4,
        num_steps=80,
        base_seed=999,
    )

    assert "First-Fit" in results
    assert "Random" in results
    assert len(results["First-Fit"].loads) == 2
    assert len(results["Random"].loads) == 2
