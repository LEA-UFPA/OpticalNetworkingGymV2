from __future__ import annotations

import jax
import jax.numpy as jnp

from .jax_state import JaxEnvParams


@jax.jit
def compute_path_free_matrix(
    link_slot_occupancy: jnp.ndarray,
    source_id: int | jnp.ndarray,
    destination_id: int | jnp.ndarray,
    params: JaxEnvParams,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Computes path-level slot occupancy and validity for K shortest paths.
    
    Returns:
        path_free: (k_paths, num_slots) int32 array (1 if free on all path links, 0 otherwise)
        valid_path: (k_paths,) boolean array (True if k-th path exists)
    """
    src = jnp.asarray(source_id, dtype=jnp.int32)
    dst = jnp.asarray(destination_id, dtype=jnp.int32)

    pair_paths = params.path_indices[src, dst]  # shape (k_paths,)
    valid_path = (pair_paths >= 0)
    safe_paths = jnp.maximum(pair_paths, 0)

    active_links = params.path_link_array[safe_paths]  # shape (k_paths, num_links)
    path_occ = jnp.max(active_links[:, :, None] * link_slot_occupancy[None, :, :], axis=1)
    path_free = (path_occ == 0).astype(jnp.int32)
    return path_free, valid_path


@jax.jit
def compute_resource_valid_matrix(
    link_slot_occupancy: jnp.ndarray,
    source_id: int | jnp.ndarray,
    destination_id: int | jnp.ndarray,
    bit_rate_idx: int | jnp.ndarray,
    params: JaxEnvParams,
) -> jnp.ndarray:
    """
    Evaluates spectrum continuity and contiguity (with +1 guard band) for all K paths,
    all modulations, and all starting slots.
    
    Returns:
        boolean array of shape (k_paths, modulations_to_consider, num_slots)
    """
    num_slots = params.num_slots
    mods = params.modulations_to_consider
    b_idx = jnp.asarray(bit_rate_idx, dtype=jnp.int32)

    path_free, valid_path = compute_path_free_matrix(link_slot_occupancy, source_id, destination_id, params)
    prefix_free = jnp.pad(jnp.cumsum(path_free, axis=-1), ((0, 0), (1, 0)))

    req_slots = params.required_slots_table[b_idx]  # shape (mods,)
    slots = jnp.arange(num_slots)                   # shape (num_slots,)

    needs_guard = (slots[None, :] + req_slots[:, None] < num_slots)
    occ_len = req_slots[:, None] + jnp.where(needs_guard, 1, 0)
    end_slot = jnp.minimum(slots[None, :] + occ_len, num_slots)

    free_end = jnp.take(prefix_free, end_slot, axis=1)       # (k_paths, mods, num_slots)
    free_start = prefix_free[:, slots][:, None, :]           # (k_paths, 1, num_slots)
    free_in_range = free_end - free_start                    # (k_paths, mods, num_slots)

    fits_in_spectrum = (slots[None, :] + req_slots[:, None] <= num_slots)[None, :, :]
    is_contiguous_free = (free_in_range == occ_len[None, :, :])
    return fits_in_spectrum & is_contiguous_free & valid_path[:, None, None]


@jax.jit
def compute_reach_valid_matrix(
    source_id: int | jnp.ndarray,
    destination_id: int | jnp.ndarray,
    params: JaxEnvParams,
) -> jnp.ndarray:
    """
    Evaluates physical reach constraints (DIST mode) for all K paths and all modulations.
    
    Returns:
        boolean array of shape (k_paths, modulations_to_consider)
    """
    src = jnp.asarray(source_id, dtype=jnp.int32)
    dst = jnp.asarray(destination_id, dtype=jnp.int32)

    pair_paths = params.path_indices[src, dst]
    safe_paths = jnp.maximum(pair_paths, 0)

    path_len = params.path_lengths_km[safe_paths]           # (k_paths,)
    reach_limit = params.modulation_maximum_reach           # (mods,)
    return (path_len[:, None] <= reach_limit[None, :])


@jax.jit
def compute_action_mask(
    link_slot_occupancy: jnp.ndarray,
    source_id: int | jnp.ndarray,
    destination_id: int | jnp.ndarray,
    bit_rate_idx: int | jnp.ndarray,
    params: JaxEnvParams,
    services_active: jnp.ndarray | None = None,
    services_path_id: jnp.ndarray | None = None,
    services_mod_idx: jnp.ndarray | None = None,
    services_start_slot: jnp.ndarray | None = None,
    services_num_slots: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """
    Computes the complete valid action mask for all (k_paths, modulations, slots) + reject action,
    incorporating dynamic XCI from active services if provided.
    
    Returns:
        uint8 array of shape (total_actions,) where 1 = valid, 0 = invalid.
        The last element (reject action) is always 1.
    """
    resource_valid = compute_resource_valid_matrix(
        link_slot_occupancy, source_id, destination_id, bit_rate_idx, params
    )
    
    if params.qot_is_dist:
        reach_ok = compute_reach_valid_matrix(source_id, destination_id, params)
        qot_ok = reach_ok[:, :, None]
    else:
        from .jax_qot import compute_qot_valid_matrix
        qot_ok = compute_qot_valid_matrix(
            source_id,
            destination_id,
            bit_rate_idx,
            params,
            services_active,
            services_path_id,
            services_mod_idx,
            services_start_slot,
            services_num_slots,
        )

    # mask_mode_code: 0=NONE, 1=RESOURCE_ONLY, 2=RESOURCE_AND_QOT
    is_none = (params.mask_mode_code == 0)
    is_resource_only = (params.mask_mode_code == 1)

    mask_3d = jnp.where(
        is_none,
        True,
        jnp.where(
            is_resource_only,
            resource_valid,
            resource_valid & qot_ok
        )
    )

    flat_mask = mask_3d.reshape(-1).astype(jnp.uint8)
    reject_val = jnp.ones((1,), dtype=jnp.uint8)
    return jnp.concatenate([flat_mask, reject_val])


__all__ = [
    "compute_action_mask",
    "compute_path_free_matrix",
    "compute_reach_valid_matrix",
    "compute_resource_valid_matrix",
]
