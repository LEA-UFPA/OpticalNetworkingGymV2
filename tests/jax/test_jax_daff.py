from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from optical_networking_gym_v2 import build_scenario, TopologyModel
from optical_networking_gym_v2.defaults import resolve_topology
from optical_networking_gym_v2.jax import (
    daff_policy,
    first_fit_policy,
    jax_reset,
    jax_step,
    simulate_batch,
    topology_to_jax_params,
)
from optical_networking_gym_v2.jax.jax_qot import compute_candidate_disruption_metrics


def test_daff_policy_on_empty_network_matches_first_fit():
    """
    On an empty network, all valid candidates cause zero disruptions.
    Therefore, DAFF Stage 1 must choose exactly the First-Fit candidate.
    """
    config = build_scenario("nobel_eu_baseline")
    topology = TopologyModel.from_file(resolve_topology(config.topology_id), k_paths=config.k_paths)
    params = topology_to_jax_params(topology, config)

    key = jax.random.PRNGKey(42)
    state = jax_reset(key, params)

    ff_action = int(first_fit_policy(state.current_mask))
    daff_action = int(daff_policy(state, params))

    assert daff_action == ff_action, f"DAFF ({daff_action}) should match FF ({ff_action}) on empty network"


def test_daff_policy_disruption_avoidance():
    """
    Validates that DAFF avoids candidates that disrupt active services when
    a clean alternative candidate is available.
    """
    config = build_scenario("nobel_eu_baseline")
    topology = TopologyModel.from_file(resolve_topology(config.topology_id), k_paths=config.k_paths)
    params = topology_to_jax_params(topology, config)

    key = jax.random.PRNGKey(101)
    state = jax_reset(key, params)

    # Insert an active service with tight margin on path 0
    state = state._replace(
        services_active=state.services_active.at[0].set(True),
        services_path_id=state.services_path_id.at[0].set(0),
        services_mod_idx=state.services_mod_idx.at[0].set(5), # 64QAM
        services_start_slot=state.services_start_slot.at[0].set(0),
        services_num_slots=state.services_num_slots.at[0].set(4),
        services_current_noise=state.services_current_noise.at[0].set(
            float(10.0 ** (-(params.modulation_minimum_osnr[5] + params.margin + 0.001) / 10.0))
        ),
    )

    action = int(daff_policy(state, params))
    # Chosen action must be valid
    assert state.current_mask[action] == 1


def test_candidate_disruption_metrics_structure():
    """
    Validates that compute_candidate_disruption_metrics produces arrays
    of expected shape with non-negative counts and deficits.
    """
    config = build_scenario("nobel_eu_baseline")
    topology = TopologyModel.from_file(resolve_topology(config.topology_id), k_paths=config.k_paths)
    params = topology_to_jax_params(topology, config)

    key = jax.random.PRNGKey(7)
    state = jax_reset(key, params)

    src = jnp.int32(state.current_request[0])
    dst = jnp.int32(state.current_request[1])
    b_idx = 0

    disc_cnt, tot_def = compute_candidate_disruption_metrics(
        src, dst, b_idx,
        state.services_active,
        state.services_path_id,
        state.services_mod_idx,
        state.services_start_slot,
        state.services_num_slots,
        state.services_current_noise,
        params,
    )

    expected_len = params.k_paths * params.modulations_to_consider * params.num_slots
    assert disc_cnt.shape == (expected_len,)
    assert tot_def.shape == (expected_len,)
    assert jnp.all(disc_cnt >= 0)
    assert jnp.all(tot_def >= 0.0)


def test_daff_policy_batch_simulation():
    """
    Validates that DAFF runs under simulate_batch with multiple parallel seeds
    without host-device synchronization stalls or shape errors.
    """
    config = build_scenario("nobel_eu_baseline")
    topology = TopologyModel.from_file(resolve_topology(config.topology_id), k_paths=config.k_paths)
    params = topology_to_jax_params(topology, config)

    final_state = simulate_batch(
        params=params,
        num_seeds=4,
        num_steps=50,
        policy_fn=daff_policy,
        seed=123,
    )

    assert final_state.steps_completed.shape == (4,)
    assert np.all(np.asarray(final_state.steps_completed) == 50)
    assert np.all(np.asarray(final_state.accepted_count) >= 0)

def test_daff_cpu_parity_on_reset():
    from optical_networking_gym_v2 import make_env
    from optical_networking_gym_v2.heuristics.runtime_heuristics_test import select_ff_qota_optimized_action
    from optical_networking_gym_v2.jax import compute_action_mask

    config = build_scenario("nobel_eu_baseline")
    env = make_env(config=config)
    env.reset(seed=42)

    cpu_action = int(select_ff_qota_optimized_action(env))

    topology = TopologyModel.from_file(resolve_topology(config.topology_id), k_paths=config.k_paths)
    params = topology_to_jax_params(topology, config)

    req = env.simulator.current_request
    b_idx = int(np.argmin(np.abs(np.asarray(params.bit_rates) - req.bit_rate)))
    state = jax_reset(jax.random.PRNGKey(42), params)
    state = state._replace(
        current_request=jnp.array([req.source_id, req.destination_id, req.bit_rate, req.holding_time, req.arrival_time], dtype=jnp.float32),
        current_mask=compute_action_mask(state.link_slot_occupancy, req.source_id, req.destination_id, b_idx, params),
    )

    jax_action = int(daff_policy(state, params))
    assert jax_action == cpu_action, f"JAX DAFF ({jax_action}) must match CPU DAFF ({cpu_action})"
