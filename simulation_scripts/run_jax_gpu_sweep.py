from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import numpy as np

from optical_networking_gym_v2 import build_scenario, TopologyModel
from optical_networking_gym_v2.defaults import resolve_topology
from optical_networking_gym_v2.jax import (
    daff_policy,
    first_fit_policy,
    random_valid_policy,
    run_load_sweep,
    topology_to_jax_params,
)


def main() -> None:
    parser = argparse.ArgumentParser(description='Executa varredura parametrizada na GPU via JAX.')
    parser.add_argument('--scenario', type=str, default='nobel_eu_baseline', help='ID do cenario (ex: nobel_eu_baseline, ring4_quickstart)')
    parser.add_argument('--loads', type=float, nargs='+', default=[100.0, 150.0, 200.0, 250.0, 300.0], help='Lista de cargas em Erlangs')
    parser.add_argument('--num-seeds', type=int, default=32, help='Numero de sementes paralelas')
    parser.add_argument('--num-steps', type=int, default=1000, help='Passos (requisicoes) por semente')
    parser.add_argument('--policy', type=str, default='daff', choices=['daff', 'first_fit', 'random'], help='Politica de alocacao')
    parser.add_argument('--margin', type=float, default=None, help='Margem de OSNR em dB (sobrescreve o cenario)')
    parser.add_argument('--output-json', type=str, default=None, help='Caminho para exportar resultados em JSON')
    args = parser.parse_args()

    print('=' * 70)
    print('   OPTICAL NETWORKING GYM V2 — SIMULADOR JAX NA GPU (CUDA/XLA)')
    print('=' * 70)
    print('Dispositivos JAX ativos:', jax.devices())
    print('Cenario:', args.scenario)
    print('Cargas (Erlangs):', args.loads)
    total_reqs = len(args.loads) * args.num_seeds * args.num_steps
    print(f'Configuracao: {args.num_seeds} sementes x {args.num_steps} passos = {total_reqs:,} requisicoes totais')
    print('Politica:', args.policy)
    if args.margin is not None:
        print('Margem de OSNR (dB):', args.margin)
    print('=' * 70)

    config = build_scenario(args.scenario)
    if args.margin is not None:
        import dataclasses
        config = dataclasses.replace(config, margin=float(args.margin))

    topology = TopologyModel.from_file(resolve_topology(config.topology_id), k_paths=config.k_paths)
    params = topology_to_jax_params(topology, config)

    if args.policy == 'daff':
        policy_fn = daff_policy
    elif args.policy == 'first_fit':
        policy_fn = first_fit_policy
    else:
        policy_fn = random_valid_policy

    print('Iniciando simulacao...')
    result = run_load_sweep(
        params=params,
        loads=args.loads,
        num_seeds=args.num_seeds,
        num_steps=args.num_steps,
        policy_fn=policy_fn,
        scenario_name=f'{args.scenario} ({args.policy})',
    )

    print('')
    print(result.summary_table())
    print('')

    if args.output_json:
        with open(args.output_json, 'w', encoding='utf-8') as f:
            json.dump(result.to_dict(), f, indent=2)
        print(f'Resultados salvos com sucesso em: {args.output_json}')


if __name__ == '__main__':
    main()
