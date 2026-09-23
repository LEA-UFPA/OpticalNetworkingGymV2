from __future__ import annotations

import jax
import jax.numpy as jnp

from .jax_state import JaxEnvParams, JaxEnvState


def compute_observation_size(params: JaxEnvParams, enable_observation: bool = True) -> int:
    """
    Computes the flat size of the GPU observation tensor.
    
    Composition:
        - Request features: 5 (src_norm, dst_norm, bit_rate_norm, holding_time_norm, arrival_time)
        - Global network features: 4 (util_mean, util_std, util_max, free_slots_ratio)
        - Per-link utilization: num_links
        - Per-path summary features: k_paths * 5 (length_norm, hops_norm, mean_util, max_util, free_ratio)
        - Path spectrum availability grid: k_paths * num_slots
    """
    if not enable_observation:
        return 0
    return int(5 + 4 + params.num_links + (params.k_paths * 5) + (params.k_paths * params.num_slots))


@jax.jit
def compute_observation(
    state: JaxEnvState,
    params: JaxEnvParams,
) -> jnp.ndarray:
    """
    Pure JAX observation builder compiled into GPU kernel.
    
    Generates structured multi-scale features:
    1. Request properties
    2. Global network congestion metrics
    3. Per-link utilization
    4. Per-path metrics along candidate K routes
    5. Per-path end-to-end continuous slot availability
    """
    num_nodes = params.num_nodes
    num_links = params.num_links
    num_slots = params.num_slots
    k_paths = params.k_paths

    occupancy = state.link_slot_occupancy  # shape (num_links, num_slots)
    occ_float = occupancy.astype(jnp.float32)

    # 1. Request features (shape: 5)
    req = state.current_request
    src = jnp.int32(req[0])
    dst = jnp.int32(req[1])
    bit_rate = req[2]
    holding_time = req[3]

    req_features = jnp.array([
        src.astype(jnp.float32) / jnp.maximum(1.0, float(num_nodes - 1)),
        dst.astype(jnp.float32) / jnp.maximum(1.0, float(num_nodes - 1)),
        bit_rate / 400.0,
        holding_time / params.mean_holding_time,
        0.0,
    ], dtype=jnp.float32)

    # 2. Per-link utilization (shape: num_links)
    link_util = jnp.mean(occ_float, axis=1)

    # 3. Global network features (shape: 4)
    net_util_mean = jnp.mean(link_util)
    net_util_std = jnp.std(link_util)
    net_util_max = jnp.max(link_util)
    free_ratio = 1.0 - net_util_mean
    global_features = jnp.array([
        net_util_mean,
        net_util_std,
        net_util_max,
        free_ratio,
    ], dtype=jnp.float32)

    # 4. Path-level features (shape: k_paths * 5)
    pair_paths = params.path_indices[src, dst]  # shape (k_paths,)
    valid_paths = (pair_paths >= 0)
    safe_paths = jnp.maximum(pair_paths, 0)

    # active_links: shape (k_paths, num_links)
    active_links = params.path_link_array[safe_paths].astype(jnp.float32)
    path_hops = jnp.maximum(1.0, params.path_hops[safe_paths].astype(jnp.float32))
    path_lengths = params.path_lengths_km[safe_paths]

    # Mean and max link utilization along each path
    path_link_utils = active_links * link_util[None, :]  # shape (k_paths, num_links)
    path_mean_util = jnp.sum(path_link_utils, axis=1) / path_hops
    path_max_util = jnp.max(path_link_utils, axis=1)

    # Path slot availability: shape (k_paths, num_slots)
    # 1 if slot is free on all links of path k, 0 otherwise
    path_occ = jnp.max(active_links[:, :, None] * occ_float[None, :, :], axis=1)
    path_free = (path_occ == 0).astype(jnp.float32)  # shape (k_paths, num_slots)
    path_free_ratio = jnp.mean(path_free, axis=1)

    path_features_matrix = jnp.stack([
        jnp.where(valid_paths, path_lengths / 5000.0, 0.0),
        jnp.where(valid_paths, path_hops / float(num_nodes), 0.0),
        jnp.where(valid_paths, path_mean_util, 0.0),
        jnp.where(valid_paths, path_max_util, 0.0),
        jnp.where(valid_paths, path_free_ratio, 0.0),
    ], axis=-1)  # shape (k_paths, 5)

    path_features_flat = path_features_matrix.reshape(-1)
    path_free_flat = path_free.reshape(-1)

    # Concatenate all feature blocks into a single 1D observation tensor
    return jnp.concatenate([
        req_features,
        global_features,
        link_util,
        path_features_flat,
        path_free_flat,
    ])


__all__ = ["compute_observation", "compute_observation_size"]
