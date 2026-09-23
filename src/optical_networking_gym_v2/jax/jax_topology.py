from __future__ import annotations

import math
from typing import Mapping
import numpy as np
import jax.numpy as jnp

from optical_networking_gym_v2.config.scenario import ScenarioConfig
from optical_networking_gym_v2.contracts.enums import MaskMode, RewardProfile
from optical_networking_gym_v2.network.topology import TopologyModel
from optical_networking_gym_v2.runtime.action_codec import total_actions
from .jax_state import JaxEnvParams


def topology_to_jax_params(
    topology: TopologyModel,
    config: ScenarioConfig,
    max_active_services: int = 512,
) -> JaxEnvParams:
    """
    Converts a CPU-based TopologyModel and ScenarioConfig into an immutable JaxEnvParams PyTree.
    """
    num_nodes = topology.node_count
    num_links = topology.link_count
    num_slots = int(config.num_spectrum_resources)
    k_paths = int(config.k_paths)
    modulations_to_consider = int(config.modulations_to_consider)
    actions_total = total_actions(config)
    episode_len = int(config.episode_length)

    total_unique_paths = len(topology.paths)

    # 1. Path-Link Incidence Matrix: shape (total_unique_paths, num_links)
    path_link_mat = np.zeros((total_unique_paths, num_links), dtype=np.int8)
    for path in topology.paths:
        for link_id in path.link_ids:
            path_link_mat[path.id, link_id] = 1

    # 2. Path lengths and hops: shape (total_unique_paths,)
    path_lengths_arr = np.array([path.length_km for path in topology.paths], dtype=np.float32)
    path_hops_arr = np.array([path.hops for path in topology.paths], dtype=np.int32)

    # 3. Path Index Lookup: shape (num_nodes, num_nodes, k_paths)
    path_indices_mat = np.full((num_nodes, num_nodes, k_paths), fill_value=-1, dtype=np.int32)
    for src in range(num_nodes):
        for dst in range(num_nodes):
            if src == dst:
                continue
            pair_paths = topology.get_paths_by_ids(src, dst)[:k_paths]
            for k_idx, p in enumerate(pair_paths):
                path_indices_mat[src, dst, k_idx] = p.id

    # 4. Modulations (ordered by modulation window matching CPU RequestAnalysisEngine)
    from optical_networking_gym_v2.runtime.request_analysis import _modulation_window_from_max_feasible
    mod_window = _modulation_window_from_max_feasible(config=config, max_feasible_modulation_index=None)
    selected_mods = [config.modulations[i] for i in mod_window]
    mod_se = np.array([m.spectral_efficiency for m in selected_mods], dtype=np.int32)
    mod_reach = np.array([m.maximum_length for m in selected_mods], dtype=np.float32)
    mod_osnr = np.array([m.minimum_osnr for m in selected_mods], dtype=np.float32)
    max_se = max(m.spectral_efficiency for m in config.modulations)

    # 5. Link Span Parameters for Physical Layer QoT
    link_span_counts = np.zeros(num_links, dtype=np.int32)
    link_span_lens_m = np.zeros(num_links, dtype=np.float64)
    link_span_atts = np.zeros(num_links, dtype=np.float64)
    link_span_nfs = np.zeros(num_links, dtype=np.float64)

    for link_id, link in enumerate(topology.links):
        link_span_counts[link_id] = len(link.spans)
        if link.spans:
            first_span = link.spans[0]
            link_span_lens_m[link_id] = first_span.length_km * 1e3
            link_span_atts[link_id] = first_span.attenuation_normalized
            link_span_nfs[link_id] = first_span.noise_figure_normalized

    launch_power = float(10.0 ** ((config.launch_power_dbm - 30.0) / 10.0))
    frequency_start = float(config.frequency_start)
    include_nli = bool(config.qot_constraint == "ASE+NLI")
    qot_is_dist = bool(config.qot_constraint == "DIST")

    # 6. Traffic parameters & Bit rates
    source = config.traffic_source if isinstance(config.traffic_source, Mapping) else {}
    raw_bit_rates = source.get("bit_rates", (10, 40, 100))
    bit_rates_tuple = tuple(float(b) for b in raw_bit_rates)
    raw_probs = source.get("bit_rate_probabilities")
    if raw_probs is None:
        probs_tuple = tuple(1.0 / len(bit_rates_tuple) for _ in bit_rates_tuple)
    else:
        probs_tuple = tuple(float(p) for p in raw_probs)

    mean_holding_time = float(source.get("mean_holding_time", config.mean_holding_time))
    if "load" in source:
        load = float(source["load"])
        mean_inter_arrival = mean_holding_time / load
    elif "mean_inter_arrival_time" in source:
        mean_inter_arrival = float(source["mean_inter_arrival_time"])
        load = mean_holding_time / mean_inter_arrival
    else:
        load = float(config.load)
        mean_inter_arrival = mean_holding_time / load

    bit_rates_arr = np.array(bit_rates_tuple, dtype=np.float32)
    bit_rate_probs_arr = np.array(probs_tuple, dtype=np.float32)

    # 7. Required Slots Table: shape (num_bit_rates, modulations_to_consider)
    channel_width = float(config.channel_width)
    req_slots = np.zeros((len(bit_rates_tuple), modulations_to_consider), dtype=np.int32)
    for b_idx, bit_rate in enumerate(bit_rates_tuple):
        for m_idx, se in enumerate(mod_se):
            req_slots[b_idx, m_idx] = int(math.ceil(bit_rate / (se * channel_width)))

    # 8. Code values for enums
    mask_mode = config.mask_mode
    if mask_mode is MaskMode.RESOURCE_ONLY:
        mask_code = 1
    else:
        mask_code = 2

    reward_profile = config.reward_profile
    reward_code = 0 if reward_profile is RewardProfile.BALANCED else 1

    return JaxEnvParams(
        num_nodes=num_nodes,
        num_links=num_links,
        num_slots=num_slots,
        k_paths=k_paths,
        modulations_to_consider=modulations_to_consider,
        total_actions=actions_total,
        episode_length=episode_len,
        path_indices=jnp.asarray(path_indices_mat),
        path_link_array=jnp.asarray(path_link_mat),
        path_lengths_km=jnp.asarray(path_lengths_arr),
        path_hops=jnp.asarray(path_hops_arr),
        modulation_spectral_efficiency=jnp.asarray(mod_se),
        modulation_maximum_reach=jnp.asarray(mod_reach),
        modulation_minimum_osnr=jnp.asarray(mod_osnr),
        frequency_slot_bandwidth=float(config.frequency_slot_bandwidth),
        frequency_start=frequency_start,
        launch_power=launch_power,
        link_span_counts=jnp.asarray(link_span_counts),
        link_span_lengths_m=jnp.asarray(link_span_lens_m),
        link_span_attenuations=jnp.asarray(link_span_atts),
        link_span_noise_figures=jnp.asarray(link_span_nfs),
        required_slots_table=jnp.asarray(req_slots),
        bit_rates=jnp.asarray(bit_rates_arr),
        bit_rate_probabilities=jnp.asarray(bit_rate_probs_arr),
        mean_inter_arrival_time=mean_inter_arrival,
        mean_holding_time=mean_holding_time,
        mask_mode_code=mask_code,
        reward_profile_code=reward_code,
        max_spectral_efficiency=max_se,
        margin=float(config.margin),
        include_nli=include_nli,
        qot_is_dist=qot_is_dist,
        max_active_services=int(max_active_services),
        phi_modulation_table=jnp.array([0.0, 1.0, 1.0, 2.0 / 3.0, 17.0 / 25.0, 69.0 / 100.0, 13.0 / 21.0], dtype=jnp.float32),
    )


__all__ = ["topology_to_jax_params"]
