from __future__ import annotations

import os
import sys
import time

os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

import jax
import numpy as np
import pandas as pd

from optical_networking_gym_v2 import build_scenario, TopologyModel
from optical_networking_gym_v2.defaults import resolve_topology
from optical_networking_gym_v2.jax import (
    first_fit_policy,
    run_load_sweep,
    topology_to_jax_params,
)


def main():
    cpu_summary_path = '/mnt/c/Users/LLM/Documents/Simulador/OpticalNetworkingGymV2/results/first_fit_09-09-2026_12h40/summary.csv'
    if not os.path.exists(cpu_summary_path):
        cpu_summary_path = r'results/first_fit_09-09-2026_12h40/summary.csv'

    df_cpu = pd.read_csv(cpu_summary_path)
    df_cpu_m1 = df_cpu[df_cpu['margin'] == 1.0].sort_values('load').reset_index(drop=True)

    loads = df_cpu_m1['load'].tolist()
    num_seeds = 10
    num_steps = 10000
    total_steps = len(loads) * num_seeds * num_steps

    print('=' * 85)
    print('   COMPARATIVO OFICIAL: CPU (CYTHON/MULTIPROCESSING) vs GPU (JAX/RTX 5090)')
    print('=' * 85)
    print(f'Dispositivos GPU detectados: {jax.devices()}')
    print(f'Topologia: Nobel-EU (28 nos, 82 links, 320 slots, K=3)')
    print(f'Margem OSNR: 1.0 dB | Cargas: {loads}')
    print(f'Configuracao: {len(loads)} cargas x {num_seeds} sementes x {num_steps:,} passos')
    print(f'Volume total de requisicoes a simular: {total_steps:,} conexoes')
    print('=' * 85)

    config = build_scenario(
        'nobel_eu_baseline',
        bit_rates=(48, 120, 240, 480),
        margin=1.0,
        launch_power_dbm=0.0,
    )
    topology = TopologyModel.from_file(resolve_topology(config.topology_id), k_paths=config.k_paths)
    params = topology_to_jax_params(topology, config)

    print('\nExecutando simulacao completa de 800.000 passos na GPU NVIDIA RTX 5090...')
    t0 = time.perf_counter()
    gpu_result = run_load_sweep(
        params=params,
        loads=loads,
        num_seeds=num_seeds,
        num_steps=num_steps,
        policy_fn=first_fit_policy,
        base_seed=445678,
        scenario_name='Nobel-EU First-Fit GPU',
    )
    gpu_total_time = time.perf_counter() - t0

    cpu_total_time = float(df_cpu_m1['elapsed_s_total'].sum())
    speedup = cpu_total_time / max(gpu_total_time, 1e-6)

    print('\n' + '=' * 85)
    print('                        RESULTADOS COMPARATIVOS')
    print('=' * 85)
    print(f'Tempo Total CPU (10.8h run, parcela margem 1.0): {cpu_total_time:,.1f} s ({cpu_total_time/60:.1f} min)')
    print(f'Tempo Total GPU (NVIDIA RTX 5090 via JAX):       {gpu_total_time:,.2f} s')
    print(f'ACELERACAO REAL (SPEEDUP):                       {speedup:,.1f}x MAIS RAPIDO NA GPU!')
    print(f'Throughput GPU:                                  {gpu_result.steps_per_second:,.0f} passos/segundo')
    print('=' * 85)
    print('')
    print('| Carga (Erlangs) | CPU Mean Pb | GPU Mean Pb | Dif. Absoluta | CPU Tempo (s) | GPU Tempo (s) | Speedup |')
    print('|---|---|---|---|---|---|---|')

    for i, load in enumerate(loads):
        cpu_pb = float(df_cpu_m1.loc[i, 'blocking_rate_mean'])
        gpu_pb = float(gpu_result.mean_blocking[i])
        diff = abs(gpu_pb - cpu_pb)
        cpu_t = float(df_cpu_m1.loc[i, 'elapsed_s_total'])
        gpu_t = gpu_total_time / len(loads)
        pt_speedup = cpu_t / max(gpu_t, 1e-6)

        print(f'| {load:15.1f} | {cpu_pb:11.4f} | {gpu_pb:11.4f} | {diff:13.4f} | {cpu_t:13.1f} | {gpu_t:13.2f} | {pt_speedup:6.1f}x |')

    print('=' * 85)


if __name__ == '__main__':
    main()
