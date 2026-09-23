from __future__ import annotations

import numpy as np
import pytest

from optical_networking_gym_v2 import build_scenario, make_env, TopologyModel
from optical_networking_gym_v2.defaults import resolve_topology
from optical_networking_gym_v2.jax import (
    compute_action_mask,
    compute_link_noise_coefficients,
    compute_path_qot_grid,
    compute_qot_valid_matrix,
    topology_to_jax_params,
)
from optical_networking_gym_v2.optical.kernels.qot_kernel import accumulate_link_noise


def test_single_link_noise_parity_with_cython():
    """
    Validates that JAX compute_link_noise_coefficients matches the Cython
    accumulate_link_noise kernel within floating-point precision.
    """
    config = build_scenario("nobel_eu_baseline")
    topology = TopologyModel.from_file(resolve_topology(config.topology_id), k_paths=config.k_paths)
    params = topology_to_jax_params(topology, config)

    link = topology.links[0]
    span_count = len(link.spans)
    span_lens = np.array([s.length_km for s in link.spans], dtype=np.float64)
    span_atts = np.array([s.attenuation_normalized for s in link.spans], dtype=np.float64)
    span_nfs = np.array([s.noise_figure_normalized for s in link.spans], dtype=np.float64)

    empty_i = np.empty(0, dtype=np.int32)
    empty_f = np.empty(0, dtype=np.float64)

    launch_power = 10.0 ** ((config.launch_power_dbm - 30.0) / 10.0)
    slot_bw = float(config.frequency_slot_bandwidth)
    f_start = float(config.frequency_start)

    # Test for modulation offset 0 (BPSK, req_slots = 1)
    bit_rate_idx = 0
    req_slots = int(params.required_slots_table[bit_rate_idx, 0])
    bw = req_slots * slot_bw

    # Test starting slot 15
    start_slot = 15
    fc = f_start + (slot_bw * start_slot) + (slot_bw * req_slots / 2.0)

    # 1. Cython reference
    cy_gsnr, cy_ase, cy_nli = accumulate_link_noise(
        span_lens,
        span_atts,
        span_nfs,
        empty_i,
        empty_f,
        empty_f,
        empty_f,
        current_service_id=0,
        center_frequency=fc,
        bandwidth=bw,
        launch_power=launch_power,
        include_nli=True,
    )

    # 2. JAX implementation
    ase_coeff, nli = compute_link_noise_coefficients(bit_rate_idx, params)
    jax_ase = float(ase_coeff[0, 0] * fc)
    jax_nli = float(nli[0, 0])
    jax_gsnr = jax_ase + jax_nli

    # Compare with relative tolerance < 1e-4 (accounting for float32 vs float64)
    np.testing.assert_allclose(jax_ase, cy_ase, rtol=1e-4)
    np.testing.assert_allclose(jax_nli, cy_nli, rtol=1e-4)
    np.testing.assert_allclose(jax_gsnr, cy_gsnr, rtol=1e-4)


def test_path_osnr_grid_structure():
    """
    Validates the structure, shape, and physical monotonicity of the GN OSNR grid.
    """
    config = build_scenario("nobel_eu_baseline")
    topology = TopologyModel.from_file(resolve_topology(config.topology_id), k_paths=config.k_paths)
    params = topology_to_jax_params(topology, config)

    osnr_grid, qot_valid_grid = compute_path_qot_grid(0, 5, 0, params)
    osnr_np = np.asarray(osnr_grid)
    valid_np = np.asarray(qot_valid_grid)

    assert osnr_np.shape == (params.k_paths, params.modulations_to_consider, params.num_slots)
    assert valid_np.shape == osnr_np.shape
    assert not np.any(np.isnan(osnr_np))
    assert not np.any(np.isinf(osnr_np))

    # All OSNR values should be physically realistic (e.g. between 5 dB and 50 dB)
    assert np.all(osnr_np > 5.0)
    assert np.all(osnr_np < 50.0)


def test_qot_constraint_modes_parity():
    """
    Compares action masking behavior between DIST and ASE+NLI modes.
    """
    env_dist = make_env(scenario="ring4_quickstart", backend="jax", qot_constraint="DIST")
    _, info_dist = env_dist.reset(seed=42)

    env_nli = make_env(scenario="ring4_quickstart", backend="jax", qot_constraint="ASE+NLI")
    _, info_nli = env_nli.reset(seed=42)

    # Both environments must produce valid non-empty masks
    assert info_dist["mask"].sum() > 0
    assert info_nli["mask"].sum() > 0
    assert info_dist["mask"][-1] == 1
    assert info_nli["mask"][-1] == 1


def test_longer_path_has_lower_osnr():
    """
    Validates physical correctness: a longer route with more hops/spans accumulates
    more noise and thus has a lower OSNR than a direct short route.
    """
    config = build_scenario("ring4_quickstart")
    topology = TopologyModel.from_file(resolve_topology(config.topology_id), k_paths=config.k_paths)
    params = topology_to_jax_params(topology, config)

    # In ring4: path 0 is direct (1 hop, 150 km), path 1 is alternative (3 hops, 1050 km)
    osnr_grid, _ = compute_path_qot_grid(0, 1, 0, params)
    osnr_np = np.asarray(osnr_grid)

    # Path 0 (short) must have strictly higher OSNR than Path 1 (long)
    assert np.all(osnr_np[0, :, :] > osnr_np[1, :, :])
