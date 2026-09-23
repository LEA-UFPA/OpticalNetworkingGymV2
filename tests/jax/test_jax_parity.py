from __future__ import annotations

import numpy as np
import pytest

from optical_networking_gym_v2 import make_env
from optical_networking_gym_v2.jax import compute_action_mask, topology_to_jax_params
from optical_networking_gym_v2.network.allocation import candidate_starts, compute_required_slots, occupied_slot_range
from optical_networking_gym_v2.network.topology import TopologyModel
from optical_networking_gym_v2.scenarios import build_scenario
from optical_networking_gym_v2.defaults import resolve_topology


def test_required_slots_parity():
    config = build_scenario("ring4_quickstart")
    topology = TopologyModel.from_file(resolve_topology(config.topology_id), k_paths=config.k_paths)
    jax_params = topology_to_jax_params(topology, config)

    for b_idx, bit_rate in enumerate(jax_params.bit_rates):
        for m_idx, se in enumerate(jax_params.modulation_spectral_efficiency):
            expected = compute_required_slots(
                bit_rate=float(bit_rate),
                spectral_efficiency=float(se),
                channel_width=float(config.channel_width),
            )
            actual = int(jax_params.required_slots_table[b_idx, m_idx])
            assert actual == expected, f"Mismatch at bit_rate={bit_rate}, se={se}: {actual} vs {expected}"


def test_action_mask_parity_on_empty_network():
    config = build_scenario("ring4_quickstart")
    topology = TopologyModel.from_file(resolve_topology(config.topology_id), k_paths=config.k_paths)
    jax_params = topology_to_jax_params(topology, config)

    occupancy = np.zeros((topology.link_count, config.num_spectrum_resources), dtype=np.int8)

    # For node pair (0, 1)
    mask = compute_action_mask(occupancy, 0, 1, 0, jax_params)
    mask_np = np.asarray(mask)

    # Reject action must be valid
    assert mask_np[-1] == 1

    # On an empty network, any candidate that fits within spectrum and reach must be valid
    # Check that at least some actions are valid
    valid_count = np.sum(mask_np[:-1])
    assert valid_count > 0


def test_occupied_slot_range_rule():
    # Verify guard band rule: occupied_end = start + num_slots + 1 unless hitting total_slots
    total_slots = 24
    start = 0
    num_slots = 4
    occ_start, occ_end = occupied_slot_range(
        service_slot_start=start,
        service_num_slots=num_slots,
        total_slots=total_slots,
    )
    assert occ_start == 0
    assert occ_end == 5  # 4 + 1 guard band

    # At boundary
    start_boundary = 20
    occ_start_b, occ_end_b = occupied_slot_range(
        service_slot_start=start_boundary,
        service_num_slots=num_slots,
        total_slots=total_slots,
    )
    assert occ_start_b == 20
    assert occ_end_b == 24  # hits total_slots, no extra slot
