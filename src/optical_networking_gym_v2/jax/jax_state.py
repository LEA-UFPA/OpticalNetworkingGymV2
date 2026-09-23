from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple
import jax
import jax.numpy as jnp


class JaxEnvState(NamedTuple):
    """
    Fixed-shape immutable PyTree representing the simulation state on device.
    
    Tensors:
        link_slot_occupancy: int8 array of shape (num_links, num_slots).
                             0 = free, 1 = occupied.
        link_slot_expiry: float32 array of shape (num_links, num_slots).
                          Scheduled release time for the connection on that slot.
        current_time: scalar float32. Simulation clock.
        current_request: float32 array of shape (5,):
                         [0] source_id (int cast to float)
                         [1] destination_id (int cast to float)
                         [2] bit_rate (float)
                         [3] holding_time (float)
                         [4] arrival_time (float)
        current_mask: uint8 array of shape (total_actions,). Valid action mask.
        request_index: scalar int32. Cumulative request counter.
        steps_completed: scalar int32. Steps taken in current episode.
        accepted_count: scalar int32. Number of successfully allocated requests.
        blocked_resources_count: scalar int32. Number of requests blocked due to lack of spectrum.
        blocked_qot_count: scalar int32. Number of requests blocked due to reach / QoT constraint.
        rejected_by_agent_count: scalar int32. Number of explicit reject actions taken.
        key: PRNGKey array of shape (2,) uint32 for functional RNG transitions.
        services_active: bool array of shape (max_active_services,).
        services_path_id: int32 array of shape (max_active_services,).
        services_mod_idx: int32 array of shape (max_active_services,).
        services_start_slot: int32 array of shape (max_active_services,).
        services_num_slots: int32 array of shape (max_active_services,).
        services_expiry: float32 array of shape (max_active_services,).
        services_current_noise: float32 array of shape (max_active_services,).
        disrupted_count: scalar int32. Cumulative count of active services disrupted.
    """
    link_slot_occupancy: jnp.ndarray
    link_slot_expiry: jnp.ndarray
    current_time: jnp.ndarray
    current_request: jnp.ndarray
    current_mask: jnp.ndarray
    request_index: jnp.ndarray
    steps_completed: jnp.ndarray
    accepted_count: jnp.ndarray
    blocked_resources_count: jnp.ndarray
    blocked_qot_count: jnp.ndarray
    rejected_by_agent_count: jnp.ndarray
    key: jnp.ndarray
    services_active: jnp.ndarray
    services_path_id: jnp.ndarray
    services_mod_idx: jnp.ndarray
    services_start_slot: jnp.ndarray
    services_num_slots: jnp.ndarray
    services_expiry: jnp.ndarray
    services_current_noise: jnp.ndarray
    disrupted_count: jnp.ndarray
    modulation_counts: jnp.ndarray
    bit_rate_requested_total: jnp.ndarray
    bit_rate_provisioned_total: jnp.ndarray
    path_counts: jnp.ndarray
    total_slots_allocated: jnp.ndarray
    total_initial_slot: jnp.ndarray
    total_osnr_margin_db: jnp.ndarray


@dataclass(frozen=True, slots=True)
class JaxEnvParams:
    """
    Static topology and simulation configuration parameters compiled into JAX functions.
    
    Custom PyTree registered so that structural integers/dimensions (num_slots, num_links, etc.)
    remain concrete static constants during JIT compilation.
    """
    # Topology dimensions (Static metadata)
    num_nodes: int
    num_links: int
    num_slots: int
    k_paths: int
    modulations_to_consider: int
    total_actions: int
    episode_length: int

    # Routing matrices (Tensors)
    path_indices: jnp.ndarray
    path_link_array: jnp.ndarray
    path_lengths_km: jnp.ndarray
    path_hops: jnp.ndarray

    # Modulation properties (Tensors)
    modulation_spectral_efficiency: jnp.ndarray
    modulation_maximum_reach: jnp.ndarray
    modulation_minimum_osnr: jnp.ndarray

    # Spectrum grid parameters (Static)
    frequency_slot_bandwidth: float
    frequency_start: float
    launch_power: float

    # Link span parameters for physical layer QoT (Tensors)
    link_span_counts: jnp.ndarray
    link_span_lengths_m: jnp.ndarray
    link_span_attenuations: jnp.ndarray
    link_span_noise_figures: jnp.ndarray

    # Slot requirements lookup table (Tensor)
    required_slots_table: jnp.ndarray

    # Traffic distribution parameters (Tensors & Static)
    bit_rates: jnp.ndarray
    bit_rate_probabilities: jnp.ndarray
    mean_inter_arrival_time: float
    mean_holding_time: float

    # Mode codes & QoT switches (Static)
    mask_mode_code: int
    reward_profile_code: int
    max_spectral_efficiency: int
    margin: float
    include_nli: bool
    qot_is_dist: bool
    max_active_services: int
    phi_modulation_table: jnp.ndarray


def _jax_env_params_flatten(params: JaxEnvParams):
    children = (
        params.path_indices,
        params.path_link_array,
        params.path_lengths_km,
        params.path_hops,
        params.modulation_spectral_efficiency,
        params.modulation_maximum_reach,
        params.modulation_minimum_osnr,
        params.link_span_counts,
        params.link_span_lengths_m,
        params.link_span_attenuations,
        params.link_span_noise_figures,
        params.required_slots_table,
        params.bit_rates,
        params.bit_rate_probabilities,
        params.phi_modulation_table,
    )
    aux_data = (
        params.num_nodes,
        params.num_links,
        params.num_slots,
        params.k_paths,
        params.modulations_to_consider,
        params.total_actions,
        params.episode_length,
        params.frequency_slot_bandwidth,
        params.frequency_start,
        params.launch_power,
        params.mean_inter_arrival_time,
        params.mean_holding_time,
        params.mask_mode_code,
        params.reward_profile_code,
        params.max_spectral_efficiency,
        params.margin,
        params.include_nli,
        params.qot_is_dist,
        params.max_active_services,
    )
    return children, aux_data


def _jax_env_params_unflatten(aux_data, children):
    (
        num_nodes,
        num_links,
        num_slots,
        k_paths,
        modulations_to_consider,
        total_actions,
        episode_length,
        frequency_slot_bandwidth,
        frequency_start,
        launch_power,
        mean_inter_arrival_time,
        mean_holding_time,
        mask_mode_code,
        reward_profile_code,
        max_spectral_efficiency,
        margin,
        include_nli,
        qot_is_dist,
        max_active_services,
    ) = aux_data
    (
        path_indices,
        path_link_array,
        path_lengths_km,
        path_hops,
        modulation_spectral_efficiency,
        modulation_maximum_reach,
        modulation_minimum_osnr,
        link_span_counts,
        link_span_lengths_m,
        link_span_attenuations,
        link_span_noise_figures,
        required_slots_table,
        bit_rates,
        bit_rate_probabilities,
        phi_modulation_table,
    ) = children
    return JaxEnvParams(
        num_nodes=num_nodes,
        num_links=num_links,
        num_slots=num_slots,
        k_paths=k_paths,
        modulations_to_consider=modulations_to_consider,
        total_actions=total_actions,
        episode_length=episode_length,
        path_indices=path_indices,
        path_link_array=path_link_array,
        path_lengths_km=path_lengths_km,
        path_hops=path_hops,
        modulation_spectral_efficiency=modulation_spectral_efficiency,
        modulation_maximum_reach=modulation_maximum_reach,
        modulation_minimum_osnr=modulation_minimum_osnr,
        frequency_slot_bandwidth=frequency_slot_bandwidth,
        frequency_start=frequency_start,
        launch_power=launch_power,
        link_span_counts=link_span_counts,
        link_span_lengths_m=link_span_lengths_m,
        link_span_attenuations=link_span_attenuations,
        link_span_noise_figures=link_span_noise_figures,
        required_slots_table=required_slots_table,
        bit_rates=bit_rates,
        bit_rate_probabilities=bit_rate_probabilities,
        mean_inter_arrival_time=mean_inter_arrival_time,
        mean_holding_time=mean_holding_time,
        mask_mode_code=mask_mode_code,
        reward_profile_code=reward_profile_code,
        max_spectral_efficiency=max_spectral_efficiency,
        margin=margin,
        include_nli=include_nli,
        qot_is_dist=qot_is_dist,
        max_active_services=max_active_services,
        phi_modulation_table=phi_modulation_table,
    )


jax.tree_util.register_pytree_node(JaxEnvParams, _jax_env_params_flatten, _jax_env_params_unflatten)
