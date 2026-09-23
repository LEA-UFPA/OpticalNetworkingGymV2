from __future__ import annotations

import jax
import jax.numpy as jnp

from .jax_state import JaxEnvState, JaxEnvParams
from .jax_qot import compute_candidate_disruption_metrics


@jax.jit
def first_fit_policy(mask: jnp.ndarray, key: jnp.ndarray | None = None) -> jnp.ndarray:
    """
    Selects the first available valid action (KSP-First-Fit order).
    
    If no valid allocation action is available, selects the final REJECT action.
    
    Args:
        mask: uint8 array of shape (..., total_actions)
        
    Returns:
        int32 array of shape (...) containing chosen action indices.
    """
    total_actions = mask.shape[-1]
    reject_action = total_actions - 1

    # Allocation actions are mask[..., :-1]
    alloc_masks = mask[..., :-1]
    has_valid = jnp.any(alloc_masks > 0, axis=-1)
    first_valid = jnp.argmax(alloc_masks > 0, axis=-1).astype(jnp.int32)

    return jnp.where(has_valid, first_valid, reject_action)


@jax.jit
def random_valid_policy(mask: jnp.ndarray, key: jnp.ndarray) -> jnp.ndarray:
    """
    Uniformly samples among valid actions for each environment.
    
    Args:
        mask: uint8 array of shape (B, total_actions)
        key: PRNGKey
        
    Returns:
        int32 array of shape (B,) containing sampled valid actions.
    """
    # Gumbel-max trick for masked categorical sampling
    total_actions = mask.shape[-1]
    logits = jnp.where(mask > 0, 0.0, -1e9)
    gumbel_noise = jax.random.gumbel(key, shape=mask.shape)
    return jnp.argmax(logits + gumbel_noise, axis=-1).astype(jnp.int32)


@jax.jit
def daff_policy(
    state: JaxEnvState,
    params: JaxEnvParams,
    key: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """
    FFQoTA_Otimizada (DAFF - Disruption-Aware First-Fit in 2 stages) implemented in pure JAX.
    
    Stage 1:
        Identifies valid candidate allocations that cause ZERO disruptions to currently active services.
        If clean candidates exist, selects the first clean candidate in KSP-First-Fit order.
        
    Stage 2 (Fallback):
        If all valid candidates disrupt at least one active service, selects the candidate minimizing:
          1. Number of interrupted active services (disruption_count)
          2. Total OSNR deficit in dB (total_deficit_db)
          3. First-Fit position (candidate action index)
          
    If no candidate is valid, selects the REJECT action.
    """
    total_actions = params.total_actions
    reject_action = total_actions - 1
    num_alloc_actions = total_actions - 1

    valid_mask = (state.current_mask[:-1] > 0)
    has_valid = jnp.any(valid_mask)

    is_qot_nli = bool(params.include_nli and not params.qot_is_dist)
    has_active_services = jnp.any(state.services_active)

    def _eval_daff():
        src = jnp.int32(state.current_request[0])
        dst = jnp.int32(state.current_request[1])
        bit_rate = state.current_request[2]
        b_idx = jnp.argmin(jnp.abs(params.bit_rates - bit_rate))

        disc_cnt, tot_def = compute_candidate_disruption_metrics(
            src,
            dst,
            b_idx,
            state.services_active,
            state.services_path_id,
            state.services_mod_idx,
            state.services_start_slot,
            state.services_num_slots,
            state.services_current_noise,
            params,
        )

        a_indices = jnp.arange(num_alloc_actions, dtype=jnp.int32)
        invalid_flag = (~valid_mask).astype(jnp.int32)
        has_disruption = (disc_cnt > 0).astype(jnp.int32)

        best_order = jnp.lexsort((a_indices, tot_def, disc_cnt, has_disruption, invalid_flag))
        return best_order[0]

    def _eval_first_fit():
        first_valid = jnp.argmax(valid_mask).astype(jnp.int32)
        return first_valid

    should_eval_daff = is_qot_nli & has_active_services & has_valid
    best_candidate = jax.lax.cond(
        should_eval_daff,
        _eval_daff,
        _eval_first_fit,
    )

    return jnp.where(has_valid, best_candidate, reject_action)


# Mark as state-dependent policy for vectorized simulation runners
daff_policy._is_state_policy = True  # type: ignore[attr-defined]


__all__ = ["daff_policy", "first_fit_policy", "random_valid_policy"]
