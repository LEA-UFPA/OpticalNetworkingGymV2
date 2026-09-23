from __future__ import annotations

from typing import Any, NamedTuple
import jax
import jax.numpy as jnp
from functools import partial
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .jax_state import JaxEnvState, JaxEnvParams
from .jax_mask import compute_action_mask
from .jax_observation import compute_observation, compute_observation_size
from .jax_qot import (
    compute_link_noise_coefficients,
    compute_single_provision_xci,
    recompute_all_services_noise,
)


class StepOutput(NamedTuple):
    state: JaxEnvState
    reward: jnp.ndarray
    terminated: jnp.ndarray
    truncated: jnp.ndarray
    status_code: jnp.ndarray


@jax.jit
def jax_reset(key: jnp.ndarray, params: JaxEnvParams) -> JaxEnvState:
    """
    Pure functional environment reset.
    Initializes a blank spectrum and generates the initial request.
    """
    num_links = params.num_links
    num_slots = params.num_slots
    max_services = params.max_active_services

    occupancy = jnp.zeros((num_links, num_slots), dtype=jnp.int8)
    expiry = jnp.zeros((num_links, num_slots), dtype=jnp.float32)

    services_active = jnp.zeros((max_services,), dtype=jnp.bool_)
    services_path_id = jnp.zeros((max_services,), dtype=jnp.int32)
    services_mod_idx = jnp.zeros((max_services,), dtype=jnp.int32)
    services_start_slot = jnp.zeros((max_services,), dtype=jnp.int32)
    services_num_slots = jnp.zeros((max_services,), dtype=jnp.int32)
    services_expiry = jnp.zeros((max_services,), dtype=jnp.float32)
    services_current_noise = jnp.zeros((max_services,), dtype=jnp.float32)
    disrupted_count = jnp.asarray(0, dtype=jnp.int32)

    k1, k2, k3, k4, k5, next_key = jax.random.split(key, 6)
    inter_arrival = jax.random.exponential(k1) * params.mean_inter_arrival_time
    arrival_time = inter_arrival
    holding_time = jax.random.exponential(k2) * params.mean_holding_time

    src = jax.random.randint(k3, shape=(), minval=0, maxval=params.num_nodes)
    raw_dst = jax.random.randint(k4, shape=(), minval=0, maxval=params.num_nodes - 1)
    dst = jnp.where(raw_dst >= src, raw_dst + 1, raw_dst)

    b_idx = jax.random.choice(k5, len(params.bit_rates), p=params.bit_rate_probabilities)
    bit_rate = params.bit_rates[b_idx]

    current_req = jnp.array([src, dst, bit_rate, holding_time, arrival_time], dtype=jnp.float32)
    current_mask = compute_action_mask(
        occupancy,
        src,
        dst,
        b_idx,
        params,
        services_active,
        services_path_id,
        services_mod_idx,
        services_start_slot,
        services_num_slots,
    )

    return JaxEnvState(
        link_slot_occupancy=occupancy,
        link_slot_expiry=expiry,
        current_time=arrival_time,
        current_request=current_req,
        current_mask=current_mask,
        request_index=jnp.asarray(0, dtype=jnp.int32),
        steps_completed=jnp.asarray(0, dtype=jnp.int32),
        accepted_count=jnp.asarray(0, dtype=jnp.int32),
        blocked_resources_count=jnp.asarray(0, dtype=jnp.int32),
        blocked_qot_count=jnp.asarray(0, dtype=jnp.int32),
        rejected_by_agent_count=jnp.asarray(0, dtype=jnp.int32),
        key=next_key,
        services_active=services_active,
        services_path_id=services_path_id,
        services_mod_idx=services_mod_idx,
        services_start_slot=services_start_slot,
        services_num_slots=services_num_slots,
        services_expiry=services_expiry,
        services_current_noise=services_current_noise,
        disrupted_count=disrupted_count,
        modulation_counts=jnp.zeros((params.modulations_to_consider,), dtype=jnp.int32),
        bit_rate_requested_total=jnp.asarray(0.0, dtype=jnp.float32),
        bit_rate_provisioned_total=jnp.asarray(0.0, dtype=jnp.float32),
        path_counts=jnp.zeros((params.k_paths,), dtype=jnp.int32),
        total_slots_allocated=jnp.asarray(0, dtype=jnp.int32),
        total_initial_slot=jnp.asarray(0, dtype=jnp.int32),
        total_osnr_margin_db=jnp.asarray(0.0, dtype=jnp.float32),
    )


@jax.jit
def jax_step(
    state: JaxEnvState,
    action: int | jnp.ndarray,
    params: JaxEnvParams,
) -> StepOutput:
    """
    Pure functional environment step.
    
    1. Decodes action -> (path_index, modulation_offset, initial_slot) or REJECT
    2. Validates against current_mask
    3. Provisions slots across path links if accepted
    4. Evaluates reward
    5. Advances simulation clock and releases expired services
    6. Generates next connection request and computes next_mask
    """
    action_int = jnp.asarray(action, dtype=jnp.int32)
    is_reject = (action_int == params.total_actions - 1)

    # Decode action
    path_stride = params.modulations_to_consider * params.num_slots
    path_idx = action_int // path_stride
    mod_and_slot = action_int % path_stride
    mod_offset = mod_and_slot // params.num_slots
    initial_slot = mod_and_slot % params.num_slots

    # Current request attributes
    src = jnp.int32(state.current_request[0])
    dst = jnp.int32(state.current_request[1])
    bit_rate = state.current_request[2]
    holding_time = state.current_request[3]
    arrival_time = state.current_request[4]

    # Find bit_rate_idx
    b_idx = jnp.argmin(jnp.abs(params.bit_rates - bit_rate))

    # Check action validity against current mask
    is_action_valid = (state.current_mask[action_int] == 1)
    can_accept = (~is_reject) & is_action_valid

    # Provisioning
    p = params.path_indices[src, dst, path_idx]
    safe_p = jnp.maximum(p, 0)
    path_links = params.path_link_array[safe_p]  # shape (num_links,)

    req_slots = params.required_slots_table[b_idx, mod_offset]
    needs_guard = (initial_slot + req_slots < params.num_slots)
    occ_len = req_slots + jnp.where(needs_guard, 1, 0)

    slots = jnp.arange(params.num_slots)
    in_range = (slots >= initial_slot) & (slots < initial_slot + occ_len)
    update_mask = path_links[:, None] & in_range[None, :]  # shape (num_links, num_slots)

    provisioned_occ = jnp.where(update_mask, 1, state.link_slot_occupancy)
    provisioned_exp = jnp.where(update_mask, arrival_time + holding_time, state.link_slot_expiry)

    post_action_occ = jnp.where(can_accept, provisioned_occ, state.link_slot_occupancy)
    post_action_exp = jnp.where(can_accept, provisioned_exp, state.link_slot_expiry)

    # Status determination:
    # 0 = ACCEPTED, 1 = BLOCKED_RESOURCES, 2 = BLOCKED_QOT, 3 = REJECTED_BY_AGENT
    path_len = params.path_lengths_km[safe_p]
    reach_limit = params.modulation_maximum_reach[mod_offset]
    is_qot_violation = (path_len > reach_limit)

    has_valid_non_reject = jnp.any(state.current_mask[:-1] > 0)
    status_code = jnp.where(
        can_accept,
        0,
        jnp.where(
            is_reject,
            jnp.where(has_valid_non_reject, 3, 1),
            jnp.where(is_qot_violation, 2, 1)
        )
    )

    # Reward calculation

    se = params.modulation_spectral_efficiency[mod_offset]
    se_norm = se.astype(jnp.float32) / float(params.max_spectral_efficiency)

    # Balanced profile
    bal_accept_reward = 1.0 + (0.20 * se_norm)
    bal_reject_penalty = jnp.where(has_valid_non_reject, 1.0, 0.15)
    bal_reward = jnp.where(
        status_code == 0,
        bal_accept_reward,
        jnp.where(
            status_code == 3,
            -bal_reject_penalty,
            jnp.where(status_code == 2, -1.20, -1.10)
        )
    )

    # Legacy profile
    leg_accept_reward = 1.0 + (0.50 * se_norm)
    leg_reward = jnp.where(
        status_code == 0,
        leg_accept_reward,
        jnp.where(status_code == 3, -2.0, -1.80)
    )

    is_balanced = (params.reward_profile_code == 0)
    reward = jnp.clip(jnp.where(is_balanced, bal_reward, leg_reward), -2.0, 2.0)

    # Metrics
    new_accepted = state.accepted_count + jnp.where(status_code == 0, 1, 0)
    new_blocked_res = state.blocked_resources_count + jnp.where(status_code == 1, 1, 0)
    new_blocked_qot = state.blocked_qot_count + jnp.where(status_code == 2, 1, 0)
    new_rejected = state.rejected_by_agent_count + jnp.where(status_code == 3, 1, 0)
    new_steps = state.steps_completed + 1
    terminated = (new_steps >= params.episode_length)
    truncated = jnp.asarray(False)

    # Active services physical QoT & disruption management
    f_slot = float(params.frequency_slot_bandwidth)
    f_start = float(params.frequency_start)
    cand_fc = (
        f_start
        + (f_slot * initial_slot.astype(jnp.float32))
        + (f_slot * req_slots.astype(jnp.float32) / 2.0)
    )
    link_ase_coeff, link_nli = compute_link_noise_coefficients(b_idx, params)
    cand_ase = jnp.dot(path_links.astype(jnp.float32), link_ase_coeff[:, mod_offset]) * cand_fc
    cand_sci = jnp.dot(path_links.astype(jnp.float32), link_nli[:, mod_offset])
    cand_base_noise = cand_ase + jnp.where(params.include_nli, cand_sci, 0.0)

    # Mutual XCI calculation
    dna, dnc = compute_single_provision_xci(
        path_idx,
        mod_offset,
        initial_slot,
        req_slots,
        src,
        dst,
        state.services_active,
        state.services_path_id,
        state.services_mod_idx,
        state.services_start_slot,
        state.services_num_slots,
        params,
    )
    delta_on_active = jnp.where(params.include_nli, dna, 0.0)
    delta_on_cand = jnp.where(params.include_nli, dnc, 0.0)

    cand_total_noise = cand_base_noise + jnp.sum(delta_on_cand)
    updated_active_noise = state.services_current_noise + delta_on_active

    # Active services disruption management — sequential worst-first cascade (matching CPU)
    free_slots = ~state.services_active
    has_free_slot = jnp.any(free_slots)
    insert_idx = jnp.argmax(free_slots)
    should_insert = can_accept & has_free_slot

    # Speculatively insert accepted candidate into services table
    cand_services_active = state.services_active.at[insert_idx].set(
        jnp.where(should_insert, True, state.services_active[insert_idx])
    )
    cand_services_path_id = state.services_path_id.at[insert_idx].set(
        jnp.where(should_insert, safe_p, state.services_path_id[insert_idx])
    )
    cand_services_mod_idx = state.services_mod_idx.at[insert_idx].set(
        jnp.where(should_insert, mod_offset, state.services_mod_idx[insert_idx])
    )
    cand_services_start_slot = state.services_start_slot.at[insert_idx].set(
        jnp.where(should_insert, initial_slot, state.services_start_slot[insert_idx])
    )
    cand_services_num_slots = state.services_num_slots.at[insert_idx].set(
        jnp.where(should_insert, req_slots, state.services_num_slots[insert_idx])
    )
    cand_services_expiry = state.services_expiry.at[insert_idx].set(
        jnp.where(should_insert, arrival_time + holding_time, state.services_expiry[insert_idx])
    )
    cand_services_noise = updated_active_noise.at[insert_idx].set(
        jnp.where(should_insert, cand_total_noise, updated_active_noise[insert_idx])
    )

    active_osnr = 10.0 * jnp.log10(1.0 / jnp.maximum(updated_active_noise, 1e-15))
    active_thresh = params.modulation_minimum_osnr[state.services_mod_idx]
    all_thresh = params.modulation_minimum_osnr[cand_services_mod_idx]
    is_existing = state.services_active

    initial_violators = can_accept & is_existing & (active_osnr < active_thresh) & (delta_on_active > 0.0)

    # Sequential cascade loop (up to 3 sequential drops)
    def cascade_step(i, carry):
        active, noise, osnr, violators, count, disr_mask = carry
        has_violator = jnp.any(violators)

        margin = jnp.where(violators, osnr - all_thresh, jnp.inf)
        worst_idx = jnp.argmin(margin)

        new_active = active.at[worst_idx].set(jnp.where(has_violator, False, active[worst_idx]))
        new_noise = noise.at[worst_idx].set(jnp.where(has_violator, 0.0, noise[worst_idx]))
        new_disr_mask = disr_mask.at[worst_idx].set(jnp.where(has_violator, True, disr_mask[worst_idx]))
        new_count = count + jnp.where(has_violator, 1, 0)

        rem_violators = violators.at[worst_idx].set(False)
        has_more = has_violator & jnp.any(rem_violators)

        recomp_noise, recomp_osnr = recompute_all_services_noise(
            new_active,
            cand_services_path_id,
            cand_services_mod_idx,
            cand_services_start_slot,
            cand_services_num_slots,
            params,
        )

        next_noise = jnp.where(has_more, recomp_noise, new_noise)
        next_osnr = jnp.where(has_more, recomp_osnr, osnr)
        next_violators = jnp.where(
            has_more,
            is_existing & new_active & (recomp_osnr < all_thresh),
            rem_violators,
        )

        return (new_active, next_noise, next_osnr, next_violators, new_count, new_disr_mask)

    init_carry = (
        cand_services_active,
        cand_services_noise,
        active_osnr,
        initial_violators,
        0,
        jnp.zeros(params.max_active_services, dtype=jnp.bool_),
    )
    final_active, final_noise, _, _, num_disrupted, disrupted_mask = jax.lax.fori_loop(
        0, 3, cascade_step, init_carry
    )

    # Release spectrum slots of disrupted services immediately
    safe_svc_paths = jnp.maximum(cand_services_path_id, 0)
    svc_links = params.path_link_array[safe_svc_paths]  # (max_services, num_links)
    A_disr = (svc_links & disrupted_mask[:, None]).astype(jnp.float32)

    svc_needs_guard = (cand_services_start_slot + cand_services_num_slots < params.num_slots)
    svc_occ_len = cand_services_num_slots + jnp.where(svc_needs_guard, 1, 0)
    B_disr = (
        (slots[None, :] >= cand_services_start_slot[:, None])
        & (slots[None, :] < (cand_services_start_slot + svc_occ_len)[:, None])
    ).astype(jnp.float32)

    disrupted_slots_mask = (jnp.matmul(A_disr.T, B_disr) > 0)
    post_action_occ = jnp.where(disrupted_slots_mask, 0, post_action_occ)
    post_action_exp = jnp.where(disrupted_slots_mask, 0.0, post_action_exp)

    prov_services_active = final_active
    prov_services_path_id = cand_services_path_id
    prov_services_mod_idx = cand_services_mod_idx
    prov_services_start_slot = cand_services_start_slot
    prov_services_num_slots = cand_services_num_slots
    prov_services_expiry = cand_services_expiry
    prov_services_noise = final_noise

    new_disrupted_total = state.disrupted_count + jnp.where(can_accept, num_disrupted, 0)

    # Cand OSNR margin
    cand_osnr_db = 10.0 * jnp.log10(1.0 / jnp.maximum(cand_total_noise, 1e-15))
    cand_osnr_req = params.modulation_minimum_osnr[mod_offset] + params.margin
    cand_margin_db = cand_osnr_db - cand_osnr_req

    new_modulation_counts = state.modulation_counts.at[mod_offset].add(
        jnp.where(can_accept, 1, 0)
    )
    new_bit_rate_req = state.bit_rate_requested_total + bit_rate
    new_bit_rate_prov = state.bit_rate_provisioned_total + jnp.where(can_accept, bit_rate, 0.0)
    path_choice = action_int // (params.modulations_to_consider * params.num_slots)
    safe_path_choice = jnp.clip(path_choice, 0, params.k_paths - 1)
    new_path_counts = state.path_counts.at[safe_path_choice].add(
        jnp.where(can_accept, 1, 0)
    )
    new_total_slots = state.total_slots_allocated + jnp.where(can_accept, req_slots, 0)
    new_total_init_slot = state.total_initial_slot + jnp.where(can_accept, initial_slot, 0)
    new_total_osnr_margin = state.total_osnr_margin_db + jnp.where(can_accept, cand_margin_db, 0.0)

    # Advance clock and clear expired services from spectrum and active table
    k1, k2, k3, k4, k5, next_key = jax.random.split(state.key, 6)
    next_dt = jax.random.exponential(k1) * params.mean_inter_arrival_time
    next_arrival_time = state.current_time + next_dt

    expired_mask = (post_action_exp <= next_arrival_time) & (post_action_occ > 0)
    cleared_occ = jnp.where(expired_mask, 0, post_action_occ)
    cleared_exp = jnp.where(expired_mask, 0.0, post_action_exp)

    is_expired_service = (prov_services_expiry <= next_arrival_time) & prov_services_active
    cleared_services_active = prov_services_active & (~is_expired_service)
    cleared_services_noise, post_exp_osnr_db = recompute_all_services_noise(
        cleared_services_active,
        prov_services_path_id,
        prov_services_mod_idx,
        prov_services_start_slot,
        prov_services_num_slots,
        params,
    )

    # Post-expiry disruption check (align with CPU simulator _prepare_next_request)
    post_exp_thresh = params.modulation_minimum_osnr[prov_services_mod_idx]
    post_exp_disrupted = cleared_services_active & (post_exp_osnr_db < post_exp_thresh)
    num_post_exp_disrupted = jnp.sum(post_exp_disrupted.astype(jnp.int32))

    cleared_services_active = cleared_services_active & (~post_exp_disrupted)
    cleared_services_noise = jnp.where(post_exp_disrupted, 0.0, cleared_services_noise)

    safe_cleared_paths = jnp.maximum(prov_services_path_id, 0)
    cleared_svc_links = params.path_link_array[safe_cleared_paths]
    A_post = (cleared_svc_links & post_exp_disrupted[:, None]).astype(jnp.float32)
    post_svc_needs_guard = (prov_services_start_slot + prov_services_num_slots < params.num_slots)
    post_svc_occ_len = prov_services_num_slots + jnp.where(post_svc_needs_guard, 1, 0)
    B_post = (
        (slots[None, :] >= prov_services_start_slot[:, None])
        & (slots[None, :] < (prov_services_start_slot + post_svc_occ_len)[:, None])
    ).astype(jnp.float32)
    post_disrupted_slots_mask = (jnp.matmul(A_post.T, B_post) > 0)
    cleared_occ = jnp.where(post_disrupted_slots_mask, 0, cleared_occ)
    cleared_exp = jnp.where(post_disrupted_slots_mask, 0.0, cleared_exp)

    final_disrupted_total = new_disrupted_total + num_post_exp_disrupted

    # Sample next request
    next_src = jax.random.randint(k2, shape=(), minval=0, maxval=params.num_nodes)
    raw_next_dst = jax.random.randint(k3, shape=(), minval=0, maxval=params.num_nodes - 1)
    next_dst = jnp.where(raw_next_dst >= next_src, raw_next_dst + 1, raw_next_dst)

    next_b_idx = jax.random.choice(k4, len(params.bit_rates), p=params.bit_rate_probabilities)
    next_bit_rate = params.bit_rates[next_b_idx]
    next_holding_time = jax.random.exponential(k5) * params.mean_holding_time

    next_mask = compute_action_mask(
        cleared_occ,
        next_src,
        next_dst,
        next_b_idx,
        params,
        cleared_services_active,
        prov_services_path_id,
        prov_services_mod_idx,
        prov_services_start_slot,
        prov_services_num_slots,
    )
    next_req = jnp.array([next_src, next_dst, next_bit_rate, next_holding_time, next_arrival_time], dtype=jnp.float32)

    next_state = JaxEnvState(
        link_slot_occupancy=cleared_occ,
        link_slot_expiry=cleared_exp,
        current_time=next_arrival_time,
        current_request=next_req,
        current_mask=next_mask,
        request_index=state.request_index + 1,
        steps_completed=new_steps,
        accepted_count=new_accepted,
        blocked_resources_count=new_blocked_res,
        blocked_qot_count=new_blocked_qot,
        rejected_by_agent_count=new_rejected,
        key=next_key,
        services_active=cleared_services_active,
        services_path_id=prov_services_path_id,
        services_mod_idx=prov_services_mod_idx,
        services_start_slot=prov_services_start_slot,
        services_num_slots=prov_services_num_slots,
        services_expiry=prov_services_expiry,
        services_current_noise=cleared_services_noise,
        disrupted_count=final_disrupted_total,
        modulation_counts=new_modulation_counts,
        bit_rate_requested_total=new_bit_rate_req,
        bit_rate_provisioned_total=new_bit_rate_prov,
        path_counts=new_path_counts,
        total_slots_allocated=new_total_slots,
        total_initial_slot=new_total_init_slot,
        total_osnr_margin_db=new_total_osnr_margin,
    )

    return StepOutput(
        state=next_state,
        reward=reward,
        terminated=terminated,
        truncated=truncated,
        status_code=status_code,
    )


class GymnasiumJaxOpticalEnv(gym.Env):
    """
    Gymnasium wrapper around the high-speed JAX simulation engine.
    Exposes familiar gym.Env interface: reset(), step(), action_masks().
    """
    metadata = {"render_modes": []}

    def __init__(
        self,
        params: JaxEnvParams,
        seed: int = 42,
        enable_observation: bool = True,
    ) -> None:
        super().__init__()
        self.params = params
        self._initial_seed = seed
        self._enable_observation = enable_observation
        self.action_space = spaces.Discrete(params.total_actions)

        # Multi-scale observation space
        obs_dim = compute_observation_size(params, enable_observation=enable_observation)
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        self._state: JaxEnvState | None = None
        self._key = jax.random.PRNGKey(seed)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._key = jax.random.PRNGKey(seed)

        self._key, reset_key = jax.random.split(self._key)
        self._state = jax_reset(reset_key, self.params)

        obs = self._get_obs(self._state)
        info = {
            "mask": np.asarray(self._state.current_mask),
            "steps_completed": int(self._state.steps_completed),
            "accepted_count": int(self._state.accepted_count),
        }
        return obs, info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._state is None:
            raise RuntimeError("reset() must be called before step()")

        step_output = jax_step(self._state, action, self.params)
        self._state = step_output.state

        obs = self._get_obs(self._state)
        reward = float(step_output.reward)
        terminated = bool(step_output.terminated)
        truncated = bool(step_output.truncated)

        info = {
            "mask": np.asarray(self._state.current_mask),
            "status_code": int(step_output.status_code),
            "steps_completed": int(self._state.steps_completed),
            "accepted_count": int(self._state.accepted_count),
            "blocked_resources_count": int(self._state.blocked_resources_count),
            "blocked_qot_count": int(self._state.blocked_qot_count),
            "rejected_by_agent_count": int(self._state.rejected_by_agent_count),
            "blocking_probability": float(
                1.0 - (self._state.accepted_count / jnp.maximum(self._state.steps_completed, 1))
            ),
        }
        return obs, reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        if self._state is None:
            raise RuntimeError("reset() must be called before action_masks()")
        return np.asarray(self._state.current_mask)

    def _get_obs(self, state: JaxEnvState) -> np.ndarray:
        if not self._enable_observation:
            return np.empty(0, dtype=np.float32)
        return np.asarray(compute_observation(state, self.params), dtype=np.float32)


__all__ = [
    "GymnasiumJaxOpticalEnv",
    "StepOutput",
    "jax_reset",
    "jax_step",
]
