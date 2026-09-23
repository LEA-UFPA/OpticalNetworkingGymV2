from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .jax_state import JaxEnvParams


# Physical Constants (matching Cython qot_kernel.pyx)
H_PLANCK: float = 6.626e-34
ABS_BETA_2: float = 21.3e-27
GAMMA: float = 1.3e-3
PI_VALUE: float = float(np.pi)
PI_SQUARED: float = float(np.pi * np.pi)
NLI_PREFACTOR_BASE: float = 8.0 / (27.0 * np.pi * 21.3e-27)


@jax.jit
def compute_link_noise_coefficients(
    bit_rate_idx: int | jnp.ndarray,
    params: JaxEnvParams,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Computes per-link ASE frequency coefficients and NLI noise power across all modulations.
    
    Returns:
        link_ase_coeff: shape (num_links, modulations_to_consider)
                        ASE noise = link_ase_coeff * center_frequency
        link_nli: shape (num_links, modulations_to_consider)
                  Self-Channel Interference (SCI) NLI noise
    """
    b_idx = jnp.asarray(bit_rate_idx, dtype=jnp.int32)
    req_slots = params.required_slots_table[b_idx]  # shape (mods,)
    bandwidths = req_slots.astype(jnp.float32) * float(params.frequency_slot_bandwidth)  # shape (mods,)

    # Link properties: shape (num_links, 1)
    span_counts = params.link_span_counts[:, None].astype(jnp.float32)
    span_lens = params.link_span_lengths_m[:, None]
    atts = params.link_span_attenuations[:, None]
    nfs = params.link_span_noise_figures[:, None]
    launch_power = float(params.launch_power)

    # 1. ASE frequency coefficient: P_ase = bandwidth * H_PLANCK * fc * (exp(2*alpha*L) - 1) * NF
    # link_ase_coeff has shape (num_links, mods)
    exp_loss = jnp.exp(2.0 * atts * span_lens) - 1.0
    link_ase_coeff = span_counts * (bandwidths[None, :] * H_PLANCK * exp_loss * nfs) / launch_power

    # 2. SCI NLI calculation (reorganized to prevent intermediate float32 underflow):
    # link_nli = span_counts * (P_launch^2 * NLI_BASE * gamma^2 * l_eff * sum_phi) / B^2
    l_eff = (1.0 - jnp.exp(-2.0 * atts * span_lens)) / (2.0 * atts)
    b_sq = bandwidths[None, :] * bandwidths[None, :]
    sum_phi = jnp.arcsinh((PI_SQUARED * ABS_BETA_2) * b_sq / (4.0 * atts))

    p_sq = float(launch_power ** 2)
    nli_const = float(NLI_PREFACTOR_BASE * (GAMMA ** 2))
    link_nli = span_counts * (p_sq * nli_const * l_eff * sum_phi) / b_sq

    return link_ase_coeff, link_nli


@jax.jit
def compute_path_qot_grid(
    source_id: int | jnp.ndarray,
    destination_id: int | jnp.ndarray,
    bit_rate_idx: int | jnp.ndarray,
    params: JaxEnvParams,
    services_active: jnp.ndarray | None = None,
    services_path_id: jnp.ndarray | None = None,
    services_mod_idx: jnp.ndarray | None = None,
    services_start_slot: jnp.ndarray | None = None,
    services_num_slots: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Computes full GN/EGN OSNR and threshold validity for all K paths,
    all modulations, and all starting slots in O(K * M * S) tensor operations,
    optionally incorporating dynamic XCI from currently active services.
    
    Returns:
        osnr_grid: shape (k_paths, modulations_to_consider, num_slots) in dB
        qot_valid_grid: shape (k_paths, modulations_to_consider, num_slots) boolean
    """
    src = jnp.asarray(source_id, dtype=jnp.int32)
    dst = jnp.asarray(destination_id, dtype=jnp.int32)
    b_idx = jnp.asarray(bit_rate_idx, dtype=jnp.int32)

    pair_paths = params.path_indices[src, dst]  # shape (k_paths,)
    valid_paths = (pair_paths >= 0)
    safe_paths = jnp.maximum(pair_paths, 0)

    # active_links: shape (k_paths, num_links)
    active_links = params.path_link_array[safe_paths].astype(jnp.float32)

    # 1. Compute per-link noise coefficients: shape (num_links, mods)
    link_ase_coeff, link_nli = compute_link_noise_coefficients(b_idx, params)

    # 2. Project onto K paths via matrix multiplication: shape (k_paths, mods)
    path_ase_coeff = jnp.matmul(active_links, link_ase_coeff)
    path_nli = jnp.matmul(active_links, link_nli)

    # 3. Center frequency grid for all modulations and slots: shape (mods, num_slots)
    req_slots = params.required_slots_table[b_idx]  # shape (mods,)
    slots = jnp.arange(params.num_slots, dtype=jnp.float32)  # shape (num_slots,)

    f_slot = float(params.frequency_slot_bandwidth)
    f_start = float(params.frequency_start)
    center_freq_grid = (
        f_start
        + (f_slot * slots[None, :])
        + (f_slot * req_slots[:, None].astype(jnp.float32) / 2.0)
    )

    # 4. Dynamic XCI from active services (if provided)
    if params.include_nli and services_active is not None:
        launch_p = float(params.launch_power)
        p_sq = float(launch_p ** 2)
        nli_const = float(NLI_PREFACTOR_BASE * (GAMMA ** 2))

        # Active services properties
        safe_s_p = jnp.maximum(services_path_id, 0)
        s_links = params.path_link_array[safe_s_p].astype(jnp.float32)  # (N, L)
        s_bw = services_num_slots.astype(jnp.float32) * f_slot  # (N,)
        safe_s_bw = jnp.maximum(s_bw, 1e9)
        s_fc = (
            f_start
            + (f_slot * services_start_slot.astype(jnp.float32))
            + (f_slot * services_num_slots.astype(jnp.float32) / 2.0)
        )  # (N,)
        s_se = params.modulation_spectral_efficiency[services_mod_idx]
        s_phi_mod = params.phi_modulation_table[s_se]  # (N,)

        # Link properties
        span_counts = params.link_span_counts.astype(jnp.float32)
        span_lens_m = params.link_span_lengths_m
        atts = params.link_span_attenuations
        l_eff = (1.0 - jnp.exp(-2.0 * atts * span_lens_m)) / (2.0 * atts)
        l_eff_a = 1.0 / (2.0 * atts)
        safe_span_lens_m = jnp.maximum(span_lens_m, 1e-10)
        l_eff_ratio = l_eff / safe_span_lens_m

        # Weighted shared link matrices
        w_l_eff = span_counts * l_eff
        W_l_eff = jnp.matmul(active_links * w_l_eff[None, :], s_links.T)  # (K, N)

        w_l_eff_ratio = span_counts * l_eff * l_eff_ratio
        W_l_eff_ratio = jnp.matmul(active_links * w_l_eff_ratio[None, :], s_links.T)  # (K, N)

        common_l_eff_a = l_eff_a[0]

        # Frequency delta between active services and candidate: shape (M, S, N)
        delta_f = s_fc[None, None, :] - center_freq_grid[:, :, None]
        safe_delta_f = jnp.where(jnp.abs(delta_f) > 1e6, jnp.abs(delta_f), 1e6)

        bw_interf = safe_s_bw[None, None, :]
        phi_mod_interf = s_phi_mod[None, None, :]

        arg1 = PI_SQUARED * ABS_BETA_2 * common_l_eff_a * bw_interf * (delta_f + bw_interf / 2.0)
        arg2 = PI_SQUARED * ABS_BETA_2 * common_l_eff_a * bw_interf * (delta_f - bw_interf / 2.0)
        phi_first = jnp.arcsinh(arg1) - jnp.arcsinh(arg2)  # (M, S, N)

        phi_second_common = (
            phi_mod_interf
            * (bw_interf / safe_delta_f)
            * (5.0 / 3.0)
        )  # (M, S, N)

        valid_active = services_active.astype(jnp.float32)
        W1 = W_l_eff * valid_active[None, :]  # (K, N)
        W2 = W_l_eff_ratio * valid_active[None, :]  # (K, N)

        term1 = jnp.einsum("msn,kn->kms", phi_first, W1)  # (K, M, S)
        term2 = jnp.einsum("msn,kn->kms", phi_second_common, W2)  # (K, M, S)

        cand_bw = req_slots.astype(jnp.float32) * f_slot  # (M,)
        cand_nli_coeff = (p_sq * nli_const) / (cand_bw * cand_bw)  # (M,)

        cand_xci = cand_nli_coeff[None, :, None] * (term1 - term2)  # (K, M, S)
    else:
        cand_xci = 0.0

    # 5. Total noise accumulation across all (K, M, S)
    path_ase = path_ase_coeff[:, :, None] * center_freq_grid[None, :, :]
    path_total_noise = jnp.where(
        params.include_nli,
        path_ase + path_nli[:, :, None] + cand_xci,
        path_ase,
    )

    # 6. OSNR in dB
    safe_noise = jnp.maximum(path_total_noise, 1e-15)
    osnr_grid = 10.0 * jnp.log10(1.0 / safe_noise)

    # 7. Threshold comparison
    required_threshold = params.modulation_minimum_osnr + params.margin
    meets_threshold = (osnr_grid >= required_threshold[None, :, None])
    
    qot_valid_grid = meets_threshold & valid_paths[:, None, None]
    return osnr_grid, qot_valid_grid


@jax.jit
def compute_qot_valid_matrix(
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
    Evaluates physical layer QoT compliance across all (K paths, modulations, slots),
    incorporating dynamic XCI from active services if provided.
    
    Switches automatically between:
    - DIST mode (distance-only based on maximum reach)
    - ASE mode (ASE noise threshold based on minimum OSNR)
    - ASE+NLI mode (full GN model with self-channel and cross-channel interference)
    
    Returns:
        boolean array of shape (k_paths, modulations_to_consider, num_slots)
    """
    if params.qot_is_dist:
        # Distance-only reach check
        from .jax_mask import compute_reach_valid_matrix
        reach_ok = compute_reach_valid_matrix(source_id, destination_id, params)
        return jnp.broadcast_to(
            reach_ok[:, :, None],
            (params.k_paths, params.modulations_to_consider, params.num_slots),
        )

    _, qot_valid_grid = compute_path_qot_grid(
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
    return qot_valid_grid


@jax.jit
def compute_candidate_disruption_metrics(
    source_id: int | jnp.ndarray,
    destination_id: int | jnp.ndarray,
    bit_rate_idx: int | jnp.ndarray,
    services_active: jnp.ndarray,
    services_path_id: jnp.ndarray,
    services_mod_idx: jnp.ndarray,
    services_start_slot: jnp.ndarray,
    services_num_slots: jnp.ndarray,
    services_current_noise: jnp.ndarray,
    params: JaxEnvParams,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Computes disruption count and total OSNR deficit (dB) across all candidate actions (K, M, S)
    against all currently active services in parallel tensor operations.

    Returns:
        cand_disruption_count: shape (k_paths * modulations_to_consider * num_slots,) int32
        cand_total_deficit: shape (k_paths * modulations_to_consider * num_slots,) float32
    """
    src = jnp.asarray(source_id, dtype=jnp.int32)
    dst = jnp.asarray(destination_id, dtype=jnp.int32)
    b_idx = jnp.asarray(bit_rate_idx, dtype=jnp.int32)

    k_path_ids = params.path_indices[src, dst]
    safe_k_path_ids = jnp.maximum(k_path_ids, 0)
    cand_links_k = params.path_link_array[safe_k_path_ids].astype(jnp.float32)

    safe_s_path_ids = jnp.maximum(services_path_id, 0)
    active_links = params.path_link_array[safe_s_path_ids].astype(jnp.float32)

    span_lens_m = params.link_span_lengths_m
    atts = params.link_span_attenuations
    l_eff = (1.0 - jnp.exp(-2.0 * atts * span_lens_m)) / (2.0 * atts)
    l_eff_a = 1.0 / (2.0 * atts)
    launch_p = float(params.launch_power)

    # TODO: This function still uses mean-span approximation (link 0 values).
    # Not critical since it is not called from jax_step(). Fix if used for mask/observation.
    mean_l_eff_a = l_eff_a[0]
    mean_l_eff = l_eff[0]
    mean_span_m = span_lens_m[0]

    shared_spans_k_s = jnp.matmul(
        cand_links_k * params.link_span_counts.astype(jnp.float32)[None, :],
        active_links.T,
    )

    req_slots = params.required_slots_table[b_idx]
    slots = jnp.arange(params.num_slots, dtype=jnp.float32)
    f_slot = float(params.frequency_slot_bandwidth)
    f_start = float(params.frequency_start)

    cand_fc_ms = (
        f_start
        + (f_slot * slots[None, :])
        + (f_slot * req_slots[:, None].astype(jnp.float32) / 2.0)
    )
    cand_bw_m = req_slots.astype(jnp.float32) * f_slot
    se_m = params.modulation_spectral_efficiency
    cand_phi_mod_m = params.phi_modulation_table[se_m]

    s_bw = services_num_slots.astype(jnp.float32) * f_slot
    safe_s_bw = jnp.maximum(s_bw, 1e9)
    s_fc = (
        f_start
        + (f_slot * services_start_slot.astype(jnp.float32))
        + (f_slot * services_num_slots.astype(jnp.float32) / 2.0)
    )
    s_thresh = params.modulation_minimum_osnr[services_mod_idx] + params.margin

    p_sq = float(launch_p ** 2)
    nli_const = float(NLI_PREFACTOR_BASE * (GAMMA ** 2))
    s_nli_coeff = (p_sq * nli_const) / (safe_s_bw * safe_s_bw)

    delta_f = cand_fc_ms[:, :, None] - s_fc[None, None, :]
    safe_delta_f = jnp.where(jnp.abs(delta_f) > 1e6, jnp.abs(delta_f), 1e6)

    bw_c = cand_bw_m[:, None, None]
    arg1 = PI_SQUARED * ABS_BETA_2 * mean_l_eff_a * bw_c * (delta_f + bw_c / 2.0)
    arg2 = PI_SQUARED * ABS_BETA_2 * mean_l_eff_a * bw_c * (delta_f - bw_c / 2.0)
    phi_first = jnp.arcsinh(arg1) - jnp.arcsinh(arg2)
    phi_second = (
        cand_phi_mod_m[:, None, None]
        * (bw_c / safe_delta_f)
        * (5.0 / 3.0)
        * (mean_l_eff / mean_span_m)
    )
    phi_ms_s = phi_first - phi_second

    # Base noise delta per span: shape (M, S, MAX_SERVICES)
    base_delta_noise = s_nli_coeff[None, None, :] * mean_l_eff * phi_ms_s
    # Total noise delta scaled by shared spans: shape (K, M, S, MAX_SERVICES)
    delta_noise = shared_spans_k_s[:, None, None, :] * base_delta_noise[None, :, :, :]

    valid_noise = jnp.where(
        services_active[None, None, None, :] & (shared_spans_k_s[:, None, None, :] > 0.0),
        delta_noise,
        0.0,
    )

    new_noise = services_current_noise[None, None, None, :] + valid_noise
    safe_new_noise = jnp.maximum(new_noise, 1e-15)
    new_osnr = 10.0 * jnp.log10(1.0 / safe_new_noise)

    deficit = jnp.maximum(0.0, s_thresh[None, None, None, :] - new_osnr)
    is_disrupted = (
        services_active[None, None, None, :]
        & (deficit > 0.0)
        & (shared_spans_k_s[:, None, None, :] > 0.0)
    )

    cand_disruption_count = jnp.sum(is_disrupted.astype(jnp.int32), axis=-1).reshape(-1)
    cand_total_deficit = jnp.sum(jnp.where(is_disrupted, deficit, 0.0), axis=-1).reshape(-1)

    return cand_disruption_count, cand_total_deficit


@jax.jit
def compute_single_provision_xci(
    path_idx: int | jnp.ndarray,
    mod_offset: int | jnp.ndarray,
    initial_slot: int | jnp.ndarray,
    req_slots: int | jnp.ndarray,
    src: int | jnp.ndarray,
    dst: int | jnp.ndarray,
    services_active: jnp.ndarray,
    services_path_id: jnp.ndarray,
    services_mod_idx: jnp.ndarray,
    services_start_slot: jnp.ndarray,
    services_num_slots: jnp.ndarray,
    params: JaxEnvParams,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Computes mutual XCI delta noise between a newly provisioned service and all currently active services.

    Returns:
        delta_noise_on_active: shape (MAX_SERVICES,)
        delta_noise_on_candidate: shape (MAX_SERVICES,)
    """
    cand_p = params.path_indices[src, dst, path_idx]
    safe_cand_p = jnp.maximum(cand_p, 0)
    cand_links = params.path_link_array[safe_cand_p].astype(jnp.float32)

    f_slot = float(params.frequency_slot_bandwidth)
    f_start = float(params.frequency_start)
    launch_p = float(params.launch_power)

    cand_fc = (
        f_start
        + (f_slot * initial_slot.astype(jnp.float32))
        + (f_slot * req_slots.astype(jnp.float32) / 2.0)
    )
    cand_bw = req_slots.astype(jnp.float32) * f_slot
    cand_se = params.modulation_spectral_efficiency[mod_offset]
    cand_phi_mod = params.phi_modulation_table[cand_se]

    safe_s_p = jnp.maximum(services_path_id, 0)
    active_links = params.path_link_array[safe_s_p].astype(jnp.float32)

    s_bw = services_num_slots.astype(jnp.float32) * f_slot
    safe_s_bw = jnp.maximum(s_bw, 1e9)
    s_fc = (
        f_start
        + (f_slot * services_start_slot.astype(jnp.float32))
        + (f_slot * services_num_slots.astype(jnp.float32) / 2.0)
    )
    s_se = params.modulation_spectral_efficiency[services_mod_idx]
    s_phi_mod = params.phi_modulation_table[s_se]

    p_sq = float(launch_p ** 2)
    nli_const = float(NLI_PREFACTOR_BASE * (GAMMA ** 2))
    s_nli_coeff = (p_sq * nli_const) / (safe_s_bw * safe_s_bw)
    cand_nli_coeff = (p_sq * nli_const) / (cand_bw * cand_bw)

    span_lens_m = params.link_span_lengths_m  # (L,)
    atts = params.link_span_attenuations  # (L,)
    l_eff = (1.0 - jnp.exp(-2.0 * atts * span_lens_m)) / (2.0 * atts)  # (L,)
    l_eff_a = 1.0 / (2.0 * atts)  # (L,)
    safe_span_lens_m = jnp.maximum(span_lens_m, 1e-10)  # (L,)

    # Per-link shared spans: (S, L) where S = max_active_services, L = num_links
    shared_link_spans = active_links * cand_links[None, :] * params.link_span_counts.astype(jnp.float32)[None, :]

    # 1. Noise added TO active services BY candidate (interferer is candidate)
    delta_f_active = cand_fc - s_fc  # (S,)
    safe_delta_f_active = jnp.where(jnp.abs(delta_f_active) > 1e6, jnp.abs(delta_f_active), 1e6)  # (S,)

    # Per-link phi computation: (S, L)
    arg1_a = PI_SQUARED * ABS_BETA_2 * l_eff_a[None, :] * cand_bw * (delta_f_active[:, None] + cand_bw / 2.0)
    arg2_a = PI_SQUARED * ABS_BETA_2 * l_eff_a[None, :] * cand_bw * (delta_f_active[:, None] - cand_bw / 2.0)
    phi_first_a = jnp.arcsinh(arg1_a) - jnp.arcsinh(arg2_a)  # (S, L)
    phi_second_a = (
        cand_phi_mod
        * (cand_bw / safe_delta_f_active[:, None])
        * (5.0 / 3.0)
        * (l_eff[None, :] / safe_span_lens_m[None, :])
    )  # (S, L)
    phi_active = phi_first_a - phi_second_a  # (S, L)

    # Per-link XCI contribution, summed over links: (S,)
    per_link_on_active = shared_link_spans * s_nli_coeff[:, None] * l_eff[None, :] * phi_active
    delta_noise_on_active = jnp.where(
        services_active,
        jnp.sum(per_link_on_active, axis=-1),
        0.0,
    )

    # 2. Noise added TO candidate BY active services (interferer is active service s)
    delta_f_cand = s_fc - cand_fc  # (S,)
    safe_delta_f_cand = jnp.where(jnp.abs(delta_f_cand) > 1e6, jnp.abs(delta_f_cand), 1e6)  # (S,)

    # Per-link phi computation: (S, L)
    arg1_c = PI_SQUARED * ABS_BETA_2 * l_eff_a[None, :] * safe_s_bw[:, None] * (delta_f_cand[:, None] + safe_s_bw[:, None] / 2.0)
    arg2_c = PI_SQUARED * ABS_BETA_2 * l_eff_a[None, :] * safe_s_bw[:, None] * (delta_f_cand[:, None] - safe_s_bw[:, None] / 2.0)
    phi_first_c = jnp.arcsinh(arg1_c) - jnp.arcsinh(arg2_c)  # (S, L)
    phi_second_c = (
        s_phi_mod[:, None]
        * (safe_s_bw[:, None] / safe_delta_f_cand[:, None])
        * (5.0 / 3.0)
        * (l_eff[None, :] / safe_span_lens_m[None, :])
    )  # (S, L)
    phi_cand = phi_first_c - phi_second_c  # (S, L)

    # Per-link XCI contribution, summed over links: (S,)
    per_link_on_cand = shared_link_spans * cand_nli_coeff * l_eff[None, :] * phi_cand
    delta_noise_on_cand = jnp.where(
        services_active,
        jnp.sum(per_link_on_cand, axis=-1),
        0.0,
    )

    return delta_noise_on_active, delta_noise_on_cand


@jax.jit
def recompute_all_services_noise(
    services_active: jnp.ndarray,
    services_path_id: jnp.ndarray,
    services_mod_idx: jnp.ndarray,
    services_start_slot: jnp.ndarray,
    services_num_slots: jnp.ndarray,
    params: JaxEnvParams,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Vectorized GN-model noise recalculation across all active services.
    Computes exact ASE, SCI, and mutual XCI for all currently active services,
    zeroing out interference from inactive/departed services.
    
    Returns:
        total_noise: shape (max_active_services,) float32
        osnr_db: shape (max_active_services,) float32
    """
    f_slot = float(params.frequency_slot_bandwidth)
    f_start = float(params.frequency_start)
    launch_p = float(params.launch_power)
    p_sq = float(launch_p ** 2)
    nli_const = float(NLI_PREFACTOR_BASE * (GAMMA ** 2))

    safe_path_ids = jnp.maximum(services_path_id, 0)
    service_links = params.path_link_array[safe_path_ids].astype(jnp.float32)

    s_bw = services_num_slots.astype(jnp.float32) * f_slot
    safe_s_bw = jnp.maximum(s_bw, 1e9)
    s_fc = (
        f_start
        + (f_slot * services_start_slot.astype(jnp.float32))
        + (f_slot * services_num_slots.astype(jnp.float32) / 2.0)
    )
    s_se = params.modulation_spectral_efficiency[services_mod_idx]
    s_phi_mod = params.phi_modulation_table[s_se]

    span_counts = params.link_span_counts.astype(jnp.float32)
    span_lens_m = params.link_span_lengths_m
    atts = params.link_span_attenuations
    nfs = params.link_span_noise_figures

    # 1. ASE Noise
    link_ase_base = span_counts * (H_PLANCK * (jnp.exp(2.0 * atts * span_lens_m) - 1.0) * nfs) / launch_p
    ase_coeff_per_service = jnp.dot(service_links, link_ase_base)
    service_ase = safe_s_bw * s_fc * ase_coeff_per_service

    # 2. SCI Noise (Self-Channel Interference)
    l_eff = (1.0 - jnp.exp(-2.0 * atts * span_lens_m)) / (2.0 * atts)
    l_eff_a = 1.0 / (2.0 * atts)

    bw_col = safe_s_bw[:, None]
    b_sq_col = bw_col * bw_col
    sum_phi_sci = jnp.arcsinh((PI_SQUARED * ABS_BETA_2) * b_sq_col / (4.0 * atts[None, :]))
    link_sci_matrix = span_counts[None, :] * (p_sq * nli_const * l_eff[None, :] * sum_phi_sci) / b_sq_col
    service_sci = jnp.sum(service_links * link_sci_matrix, axis=-1)

    # 3. XCI Noise (Cross-Channel Interference) — per-link weighted decomposition
    # Uses weighted matmul to account for per-link span parameters without (N, N, L) tensors.
    # phi_first uses l_eff_a[0] (exact for uniform fiber attenuation, typical for deployed networks).
    # phi_second decomposes into a per-pair factor times a per-link l_eff^2/span_m weight.
    safe_span_lens_m = jnp.maximum(span_lens_m, 1e-10)  # (L,)
    l_eff_ratio = l_eff / safe_span_lens_m  # (L,) = l_eff[l] / span_m[l]

    # Weighted shared-path matrices via matmul (avoids large 3D tensors)
    # W_l_eff[i,j] = sum_l(links_i[l] * links_j[l] * spans[l] * l_eff[l])
    w_l_eff = span_counts * l_eff  # (L,)
    W_l_eff = jnp.matmul(service_links * w_l_eff[None, :], service_links.T)  # (N, N)

    # W_l_eff_ratio[i,j] = sum_l(links_i[l] * links_j[l] * spans[l] * l_eff[l]^2 / span_m[l])
    w_l_eff_ratio = span_counts * l_eff * l_eff_ratio  # (L,)
    W_l_eff_ratio = jnp.matmul(service_links * w_l_eff_ratio[None, :], service_links.T)  # (N, N)

    # phi_first: l_eff_a = 1/(2*alpha) is constant for uniform fiber attenuation
    common_l_eff_a = l_eff_a[0]

    delta_f = s_fc[None, :] - s_fc[:, None]  # (N, N)
    safe_delta_f = jnp.where(jnp.abs(delta_f) > 1e6, jnp.abs(delta_f), 1e6)

    bw_interf = safe_s_bw[None, :]  # (1, N)
    phi_mod_interf = s_phi_mod[None, :]  # (1, N)

    arg1 = PI_SQUARED * ABS_BETA_2 * common_l_eff_a * bw_interf * (delta_f + bw_interf / 2.0)
    arg2 = PI_SQUARED * ABS_BETA_2 * common_l_eff_a * bw_interf * (delta_f - bw_interf / 2.0)
    phi_first = jnp.arcsinh(arg1) - jnp.arcsinh(arg2)  # (N, N)

    # phi_second_common: the part without per-link l_eff/span_m ratio
    phi_second_common = (
        phi_mod_interf
        * (bw_interf / safe_delta_f)
        * (5.0 / 3.0)
    )  # (N, N)

    # XCI[i,j] = nli_coeff_i * (phi_first[i,j] * W_l_eff[i,j] - phi_second[i,j] * W_l_eff_ratio[i,j])
    s_nli_coeff_victim = (p_sq * nli_const) / b_sq_col  # (N, 1)
    pairwise_xci = s_nli_coeff_victim * (phi_first * W_l_eff - phi_second_common * W_l_eff_ratio)

    shared_spans = jnp.matmul(service_links * span_counts[None, :], service_links.T)  # for valid_pair
    eye_mask = jnp.eye(params.max_active_services, dtype=jnp.bool_)
    valid_pair = (
        services_active[:, None]
        & services_active[None, :]
        & (~eye_mask)
        & (shared_spans > 0.0)
    )
    valid_xci = jnp.where(valid_pair, pairwise_xci, 0.0)
    service_xci = jnp.sum(valid_xci, axis=-1)

    total_noise = jnp.where(
        services_active,
        service_ase + jnp.where(params.include_nli, service_sci + service_xci, 0.0),
        0.0,
    )
    safe_noise = jnp.maximum(total_noise, 1e-15)
    osnr_db = 10.0 * jnp.log10(1.0 / safe_noise)

    return total_noise, osnr_db


__all__ = [
    "ABS_BETA_2",
    "GAMMA",
    "H_PLANCK",
    "NLI_PREFACTOR_BASE",
    "PI_SQUARED",
    "PI_VALUE",
    "compute_candidate_disruption_metrics",
    "compute_link_noise_coefficients",
    "compute_path_qot_grid",
    "compute_qot_valid_matrix",
    "compute_single_provision_xci",
    "recompute_all_services_noise",
]

