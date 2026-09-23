from __future__ import annotations

"""
run_daff_jax_simulation.py
==========================
Script dedicado para execução em larga escala da heurística DAFF (FFQoTA Otimizada)
acelerada por GPU via JAX (CUDA/XLA).

Gera exatamente a mesma estrutura de relatórios da versão CPU:
  - results/daff_jax_DD-MM-YYYY_HHhMM/
      * episodes.csv             (gravação incremental em tempo real de cada episódio)
      * network_metrics.csv      (gravação incremental de métricas avançadas de rede)
      * summary.csv              (médias e consolidação estatística por ponto da grade)
      * parametros_simulacao.txt (relatório completo de parâmetros e tabela de sementes)
      * progresso.txt            (status em tempo real atualizado a cada ponto)
      * plots/                   (pasta reservada para gráficos)
"""

import argparse
import csv
import dataclasses
from datetime import datetime
import os
from pathlib import Path
import random
import statistics
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optical_networking_gym_v2 import build_scenario, TopologyModel, ScenarioConfig, BUILTIN_TOPOLOGY_DIR, get_modulations
from optical_networking_gym_v2.defaults import resolve_topology
from optical_networking_gym_v2.utils.experiment_utils import DEFAULT_MODULATION_NAMES
from optical_networking_gym_v2.jax import (
    daff_policy,
    first_fit_policy,
    random_valid_policy,
    topology_to_jax_params,
)
from optical_networking_gym_v2.jax.jax_sweep import _make_batch_simulator

RESULTS_ROOT_DIR = PROJECT_ROOT / "results"

DEFAULT_LOADS = [100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 450.0]
DEFAULT_MARGINS = [0.0, 1.0, 2.0, 3.0]
DEFAULT_EPISODE_LENGTH = 10000
DEFAULT_EPISODES_PER_POINT = 10
MODULATIONS_TO_CONSIDER = 6

EPISODES_FIELDNAMES = [
    "policy",
    "topology_id",
    "load",
    "margin",
    "seed_base",
    "episode_index",
    "episode_seed",
    "steps_requested",
    "processed",
    "accepted",
    "served",
    "blocking_rate",
    "served_rate",
    "effective_loss_rate",
    "blocked_resources",
    "blocked_qot",
    "rejected_by_agent",
    "disrupted",
    "dropped_qot",
    "disruption_rate",
    "mod_bpsk",
    "mod_qpsk",
    "mod_8qam",
    "mod_16qam",
    "mod_32qam",
    "mod_64qam",
    "avg_spectral_efficiency",
    "elapsed_s",
]

NETWORK_METRICS_FIELDNAMES = [
    "policy",
    "topology_id",
    "load",
    "margin",
    "seed_base",
    "episode_index",
    "episode_seed",
    "steps_requested",
    "processed",
    "accepted",
    "bit_rate_requested_gbps",
    "bit_rate_provisioned_gbps",
    "bandwidth_blocking_rate",
    "blocked_resources_rate",
    "blocked_qot_rate",
    "pct_blocked_due_to_resources",
    "pct_blocked_due_to_qot",
    "avg_network_occupancy",
    "max_link_occupancy",
    "active_services_at_end",
    "k0_count",
    "k1_count",
    "k2_count",
    "k0_pct",
    "k1_pct",
    "k2_pct",
    "avg_osnr_margin_db",
    "avg_fragmentation_shannon_entropy",
    "avg_fragmentation_route_cuts",
    "avg_fragmentation_route_rss",
    "avg_slots_per_service",
    "avg_initial_slot_index",
    "elapsed_s",
]


def build_scenario_config(load: float, margin: float, episode_length: int) -> ScenarioConfig:
    return ScenarioConfig(
        scenario_id=f"nobel-eu_jax_daff_load{int(load) if float(load).is_integer() else load}_margin{margin:g}",
        topology_id="nobel-eu",
        topology_dir=BUILTIN_TOPOLOGY_DIR,
        k_paths=3,
        num_spectrum_resources=320,
        episode_length=episode_length,
        max_span_length_km=80.0,
        default_attenuation_db_per_km=0.2,
        default_noise_figure_db=4.5,
        bit_rates=(48, 120, 240, 480),
        load=float(load),
        mean_holding_time=10800.0,
        qot_constraint="ASE+NLI",
        measure_disruptions=True,
        drop_on_disruption=True,
        frequency_start=(3e8 / 1565e-9),
        frequency_slot_bandwidth=12.5e9,
        launch_power_dbm=0.0,
        margin=float(margin),
        bandwidth=4e12,
        modulations=get_modulations(DEFAULT_MODULATION_NAMES),
        modulations_to_consider=MODULATIONS_TO_CONSIDER,
        enable_observation=False,
        seed=42,
    )


def build_summary_rows(results: list[dict]) -> list[dict]:
    grouped: dict[tuple[float, float], list[dict]] = {}
    for res in results:
        key = (float(res["load"]), float(res["margin"]))
        grouped.setdefault(key, []).append(res)

    summary_rows = []
    for (load, margin), rows in sorted(grouped.items()):
        episodes_count = len(rows)
        blocking_rates = [r["blocking_rate"] for r in rows]
        served_rates = [r["served_rate"] for r in rows]
        loss_rates = [r["effective_loss_rate"] for r in rows]
        disrupted_counts = [r["disrupted"] for r in rows]
        disruption_rates = [r["disruption_rate"] for r in rows]
        elapsed_times = [r["elapsed_s"] for r in rows]

        bpsk_counts = [r.get("mod_bpsk", 0) for r in rows]
        qpsk_counts = [r.get("mod_qpsk", 0) for r in rows]
        qam8_counts = [r.get("mod_8qam", 0) for r in rows]
        qam16_counts = [r.get("mod_16qam", 0) for r in rows]
        qam32_counts = [r.get("mod_32qam", 0) for r in rows]
        qam64_counts = [r.get("mod_64qam", 0) for r in rows]
        avg_se_list = [r.get("avg_spectral_efficiency", 0.0) for r in rows]

        total_acc = sum(r.get("accepted", 0) for r in rows)
        tot_bpsk = sum(bpsk_counts)
        tot_qpsk = sum(qpsk_counts)
        tot_8qam = sum(qam8_counts)
        tot_16qam = sum(qam16_counts)
        tot_32qam = sum(qam32_counts)
        tot_64qam = sum(qam64_counts)

        bbp_list = [r.get("bandwidth_blocking_rate", 0.0) for r in rows]
        blk_res_pct = [r.get("pct_blocked_due_to_resources", 0.0) for r in rows]
        blk_qot_pct = [r.get("pct_blocked_due_to_qot", 0.0) for r in rows]
        net_occ_list = [r.get("avg_network_occupancy", 0.0) for r in rows]
        max_occ_list = [r.get("max_link_occupancy", 0.0) for r in rows]
        k0_pct_list = [r.get("k0_pct", 0.0) for r in rows]
        k1_pct_list = [r.get("k1_pct", 0.0) for r in rows]
        k2_pct_list = [r.get("k2_pct", 0.0) for r in rows]
        osnr_marg_list = [r.get("avg_osnr_margin_db", 0.0) for r in rows]
        entropy_list = [r.get("avg_fragmentation_shannon_entropy", 0.0) for r in rows]
        slots_list = [r.get("avg_slots_per_service", 0.0) for r in rows]

        summary_rows.append({
            "policy": rows[0]["policy"],
            "topology_id": rows[0]["topology_id"],
            "load": load,
            "margin": margin,
            "episodes": episodes_count,
            "requests_per_episode": rows[0]["steps_requested"],
            "total_requests": sum(r["processed"] for r in rows),
            "blocking_rate_mean": statistics.fmean(blocking_rates),
            "blocking_rate_std": statistics.stdev(blocking_rates) if len(blocking_rates) > 1 else 0.0,
            "served_rate_mean": statistics.fmean(served_rates),
            "served_rate_std": statistics.stdev(served_rates) if len(served_rates) > 1 else 0.0,
            "effective_loss_rate_mean": statistics.fmean(loss_rates),
            "effective_loss_rate_std": statistics.stdev(loss_rates) if len(loss_rates) > 1 else 0.0,
            "disrupted_mean": statistics.fmean(disrupted_counts),
            "disrupted_std": statistics.stdev(disrupted_counts) if len(disrupted_counts) > 1 else 0.0,
            "disruption_rate_mean": statistics.fmean(disruption_rates),
            "disruption_rate_std": statistics.stdev(disruption_rates) if len(disruption_rates) > 1 else 0.0,
            "bandwidth_blocking_rate_mean": statistics.fmean(bbp_list),
            "bandwidth_blocking_rate_std": statistics.stdev(bbp_list) if len(bbp_list) > 1 else 0.0,
            "pct_blocked_due_to_resources_mean": statistics.fmean(blk_res_pct),
            "pct_blocked_due_to_qot_mean": statistics.fmean(blk_qot_pct),
            "avg_network_occupancy_mean": statistics.fmean(net_occ_list),
            "max_link_occupancy_mean": statistics.fmean(max_occ_list),
            "k0_pct_mean": statistics.fmean(k0_pct_list),
            "k1_pct_mean": statistics.fmean(k1_pct_list),
            "k2_pct_mean": statistics.fmean(k2_pct_list),
            "avg_osnr_margin_db_mean": statistics.fmean(osnr_marg_list),
            "avg_fragmentation_shannon_entropy_mean": statistics.fmean(entropy_list),
            "avg_slots_per_service_mean": statistics.fmean(slots_list),
            "mod_bpsk_mean": statistics.fmean(bpsk_counts),
            "mod_qpsk_mean": statistics.fmean(qpsk_counts),
            "mod_8qam_mean": statistics.fmean(qam8_counts),
            "mod_16qam_mean": statistics.fmean(qam16_counts),
            "mod_32qam_mean": statistics.fmean(qam32_counts),
            "mod_64qam_mean": statistics.fmean(qam64_counts),
            "mod_bpsk_pct": (tot_bpsk / total_acc * 100.0) if total_acc > 0 else 0.0,
            "mod_qpsk_pct": (tot_qpsk / total_acc * 100.0) if total_acc > 0 else 0.0,
            "mod_8qam_pct": (tot_8qam / total_acc * 100.0) if total_acc > 0 else 0.0,
            "mod_16qam_pct": (tot_16qam / total_acc * 100.0) if total_acc > 0 else 0.0,
            "mod_32qam_pct": (tot_32qam / total_acc * 100.0) if total_acc > 0 else 0.0,
            "mod_64qam_pct": (tot_64qam / total_acc * 100.0) if total_acc > 0 else 0.0,
            "avg_spectral_efficiency_mean": statistics.fmean(avg_se_list),
            "avg_spectral_efficiency_std": statistics.stdev(avg_se_list) if len(avg_se_list) > 1 else 0.0,
            "elapsed_s_mean": statistics.fmean(elapsed_times),
            "elapsed_s_total": sum(elapsed_times),
        })

    return summary_rows


def update_progress_file(output_dir: Path, completed: int, total: int, start_time: float, last_res: dict, heuristic_name: str = "DAFF") -> None:
    elapsed = time.perf_counter() - start_time
    pct = (completed / total) * 100 if total > 0 else 0.0
    rate = completed / elapsed if elapsed > 0 else 0.0
    remaining_s = (total - completed) / rate if rate > 0 else 0.0

    elapsed_str = f"{int(elapsed // 3600):02d}h {int((elapsed % 3600) // 60):02d}m {int(elapsed % 60):02d}s"
    rem_str = f"{int(remaining_s // 3600):02d}h {int((remaining_s % 3600) // 60):02d}m {int(remaining_s % 60):02d}s"

    bar_width = 40
    filled = int(bar_width * completed // total) if total > 0 else 0
    bar = "=" * filled + "-" * (bar_width - filled)

    prog_file = output_dir / "progresso.txt"
    lines = [
        "================================================================================",
        f"PROGRESSO DA SIMULACAO GPU (JAX/CUDA) - {heuristic_name.upper()}",
        "================================================================================",
        f"Status Atual     : [{bar}] {pct:6.2f}% ({completed}/{total} episodios)",
        f"Tempo Decorrido  : {elapsed_str}",
        f"Tempo Restante   : {rem_str} (estimado)",
        f"Vazao Atual      : {rate:.3f} episodios/s (~{rate * last_res.get('steps_requested', 10000):.0f} reqs/s)",
        "--------------------------------------------------------------------------------",
        "Ultimo Episodio Concluido:",
        f"  - Carga / Margem     : {last_res['load']:.1f} Erlangs / {last_res['margin']:.1f} dB",
        f"  - Semente            : {last_res['seed_base']}",
        f"  - Bloqueio Req / BBP : {last_res['blocking_rate'] * 100:.2f}% / {last_res.get('bandwidth_blocking_rate', 0.0) * 100:.2f}%",
        f"  - Taxa de Atendimento: {last_res['served_rate'] * 100:.2f}%",
        f"  - Quedas/Disrupcoes  : {last_res['disrupted']} ({last_res['disruption_rate'] * 100:.3f}%)",
        f"  - Ocupacao Rede/Max  : {last_res.get('avg_network_occupancy', 0.0) * 100:.1f}% / {last_res.get('max_link_occupancy', 0.0) * 100:.1f}%",
        f"  - Modulacoes (64/32/16/8QAM/QPSK/BPSK): {last_res.get('mod_64qam', 0)} / {last_res.get('mod_32qam', 0)} / {last_res.get('mod_16qam', 0)} / {last_res.get('mod_8qam', 0)} / {last_res.get('mod_qpsk', 0)} / {last_res.get('mod_bpsk', 0)} (SE medio: {last_res.get('avg_spectral_efficiency', 0.0):.2f} b/s/Hz)",
        f"  - Tempo do Episodio  : {last_res['elapsed_s']:.2f}s",
        "================================================================================",
    ]
    with open(prog_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_parameters_file(
    output_dir: Path,
    *,
    heuristic_name: str,
    start_dt: datetime,
    end_dt: datetime,
    total_elapsed_s: float,
    loads: list[float],
    margins: list[float],
    requests_per_episode: int,
    episodes_per_point: int,
    results: list[dict],
) -> Path:
    params_file = output_dir / "parametros_simulacao.txt"
    total_tasks = len(results)
    total_requests = total_tasks * requests_per_episode

    devices_str = ", ".join(str(d) for d in jax.devices())
    minutes = int(total_elapsed_s // 60)
    seconds = total_elapsed_s % 60

    lines = [
        "=" * 80,
        "RELATÓRIO DE PARÂMETROS E CONFIGURAÇÃO DA SIMULAÇÃO JAX (GPU)",
        "OpticalNetworkingGymV2 — Acelerador XLA / CUDA",
        "=" * 80,
        "",
        "--------------------------------------------------------------------------------",
        "1. IDENTIFICAÇÃO E EXECUÇÃO",
        "--------------------------------------------------------------------------------",
        f"Heurística Simulada       : {heuristic_name}",
        f"Motor de Execução         : JAX / XLA (GPU Nativa)",
        f"Dispositivos Aceleradores : {devices_str}",
        f"Data e Hora de Início     : {start_dt.strftime('%d/%m/%Y %H:%M:%S')}",
        f"Data e Hora de Término    : {end_dt.strftime('%d/%m/%Y %H:%M:%S')}",
        f"Tempo Total de Execução   : {minutes}min {seconds:.2f}s ({total_elapsed_s:.2f} segundos)",
        f"Diretório dos Resultados  : {output_dir.resolve()}",
        "",
        "--------------------------------------------------------------------------------",
        "2. TOPOLOGIA E RECURSOS DE REDE",
        "--------------------------------------------------------------------------------",
        "Topologia                 : Nobel-EU (nobel-eu)",
        "Número de Nós             : 28 nós",
        "Número de Enlaces         : 41 enlaces bidirecionais (82 links unidirecionais)",
        "Caminhos Candidatos (k-SP): 3 caminhos mais curtos pré-computados",
        "Slots Espectrais por Link : 320 slots flexíveis",
        "Largura de Banda por Slot : 12.5 GHz",
        "Largura de Banda Total    : 4.0 THz (Banda C)",
        "Frequência Inicial        : 191.69 THz (1565.0 nm)",
        "",
        "--------------------------------------------------------------------------------",
        "3. FORMATOS DE MODULAÇÃO AVALIADOS",
        "--------------------------------------------------------------------------------",
        "Modulações Consideradas   : 6 formatos",
        "  - BPSK   : 1 bit/símbolo, Limiar OSNR mínimo:  6.00 dB",
        "  - QPSK   : 2 bits/símbolo, Limiar OSNR mínimo:  9.00 dB",
        "  - 8QAM   : 3 bits/símbolo, Limiar OSNR mínimo: 13.00 dB",
        "  - 16QAM  : 4 bits/símbolo, Limiar OSNR mínimo: 16.00 dB",
        "  - 32QAM  : 5 bits/símbolo, Limiar OSNR mínimo: 19.50 dB",
        "  - 64QAM  : 6 bits/símbolo, Limiar OSNR mínimo: 23.00 dB",
        "",
        "--------------------------------------------------------------------------------",
        "4. MODELO DE TRÁFEGO E DEMANDAS",
        "--------------------------------------------------------------------------------",
        f"Requisições por Episódio  : {requests_per_episode:,}",
        f"Taxas de Bits Possíveis   : 48, 120, 240, 480 Gbps (distribuição uniforme)",
        f"Tempo Médio de Retenção   : 10.800 s (3.0 horas)",
        f"Cargas de Tráfego Testadas: {loads} Erlangs ({len(loads)} valores)",
        f"Margens de OSNR Testadas  : {margins} dB ({len(margins)} valores)",
        f"Episódios por Ponto       : {episodes_per_point}",
        f"Total de Episódios        : {total_tasks}",
        f"Total de Requisições      : {total_requests:,}",
        "",
        "--------------------------------------------------------------------------------",
        "5. CAMADA FÍSICA (QoT) E DISRUPÇÕES",
        "--------------------------------------------------------------------------------",
        "Modelo de QoT             : ASE + NLI (analítico com ruído de emissão e não-linear)",
        "Potência de Lançamento    : 0.0 dBm (1.0 mW)",
        "Comprimento Máximo de Span: 80.0 km",
        "Atenuação Linear da Fibra : 0.2 dB/km",
        "Figura de Ruído EDFA      : 4.5 dB",
        "Medição de Disrupções     : Ativada (measure_disruptions = True)",
        "Derrubar por Disrupção    : Ativado (drop_on_disruption = True)",
        "",
        "--------------------------------------------------------------------------------",
        "6. TABELA DE SEMENTES UTILIZADAS (REPRODUTIBILIDADE)",
        "--------------------------------------------------------------------------------",
        f"{'Carga (Erl)':>12} | {'Margem (dB)':>12} | {'Episódio':>10} | {'Semente (Seed)':>16}",
        "-" * 60,
    ]

    for res in sorted(results, key=lambda x: (x["load"], x["margin"], x["episode_index"])):
        lines.append(
            f"{res['load']:>12.1f} | {res['margin']:>12.1f} | {res['episode_index']:>10} | {res['seed_base']:>16}"
        )

    lines.extend([
        "-" * 60,
        "",
        "--------------------------------------------------------------------------------",
        "7. ARQUIVOS GERADOS NESTA PASTA",
        "--------------------------------------------------------------------------------",
        "  - episodes.csv             : Métricas de requisição, perdas e modulações por episódio",
        "  - network_metrics.csv      : Métricas avançadas de rede, BBP, fragmentação, ocupação e rotas",
        "  - summary.csv              : Resumo estatístico consolidado por ponto de simulação (médias e desvios)",
        "  - parametros_simulacao.txt : Este relatório com documentação completa dos parâmetros",
        "  - progresso.txt            : Status do progresso da execução em tempo real",
        "  - plots/                   : Pasta reservada para os gráficos gerados",
        "=" * 80,
    ])

    with open(params_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return params_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Executa simulação de larga escala na GPU via JAX.")
    parser.add_argument("--loads", type=float, nargs="+", default=DEFAULT_LOADS, help="Cargas de tráfego em Erlangs")
    parser.add_argument("--margins", type=float, nargs="+", default=DEFAULT_MARGINS, help="Margens de OSNR em dB")
    parser.add_argument("--episodes-per-point", type=int, default=DEFAULT_EPISODES_PER_POINT, help="Episódios por ponto")
    parser.add_argument("--requests", type=int, default=DEFAULT_EPISODE_LENGTH, help="Requisições por episódio")
    parser.add_argument("--policy", type=str, default="daff", choices=["daff", "first_fit", "random"], help="Heurística")
    parser.add_argument("--output-dir", type=str, default=None, help="Diretório de saída customizado")
    args = parser.parse_args()

    start_dt = datetime.now()
    timestamp_str = start_dt.strftime("%d-%m-%Y_%Hh%M")

    policy_prefix = "daff_jax" if args.policy == "daff" else f"{args.policy}_jax"
    if args.output_dir:
        output_dir = Path(args.output_dir).resolve()
    else:
        output_dir = RESULTS_ROOT_DIR / f"{policy_prefix}_{timestamp_str}"

    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    total_tasks = len(args.loads) * len(args.margins) * args.episodes_per_point
    total_requests = total_tasks * args.requests

    print("=" * 80)
    print("  SIMULAÇÃO ACELERADA POR GPU (JAX/CUDA) — OPTICAL NETWORKING GYM V2")
    print("=" * 80)
    print(f"  Dispositivos JAX ativos   : {jax.devices()}")
    print(f"  Heurística                : {args.policy.upper()}")
    print(f"  Requisições por episódio  : {args.requests:,}")
    print(f"  Episódios por ponto       : {args.episodes_per_point}")
    print(f"  Cargas (Erlangs)          : {args.loads} ({len(args.loads)} pontos)")
    print(f"  Margens de OSNR (dB)      : {args.margins} ({len(args.margins)} pontos)")
    print(f"  Total de episódios        : {total_tasks} episódios ({len(args.loads) * len(args.margins)} grades)")
    print(f"  Total de requisições      : {total_requests:,}")
    print(f"  Diretório de saída        : {output_dir}")
    print("=" * 80)

    episodes_csv = output_dir / "episodes.csv"
    network_metrics_csv = output_dir / "network_metrics.csv"
    ep_file = open(episodes_csv, "w", encoding="utf-8", newline="")
    net_file = open(network_metrics_csv, "w", encoding="utf-8", newline="")
    ep_writer = csv.DictWriter(ep_file, fieldnames=EPISODES_FIELDNAMES)
    ep_writer.writeheader()
    net_writer = csv.DictWriter(net_file, fieldnames=NETWORK_METRICS_FIELDNAMES)
    net_writer.writeheader()

    if args.policy == "daff":
        policy_fn = daff_policy
        heuristic_name = "DAFF Relaxada (FFQoTA Otimizada)"
    elif args.policy == "first_fit":
        policy_fn = first_fit_policy
        heuristic_name = "First Fit"
    else:
        policy_fn = random_valid_policy
        heuristic_name = "Random Valid"

    start_time = time.perf_counter()
    results: list[dict] = []
    completed_episodes = 0

    base_config = build_scenario_config(load=100.0, margin=0.0, episode_length=args.requests)
    topology = TopologyModel.from_file(resolve_topology(base_config.topology_id), k_paths=base_config.k_paths)

    for margin in args.margins:
        cfg_m = dataclasses.replace(base_config, margin=float(margin))
        params_m = topology_to_jax_params(topology, cfg_m, max_active_services=512)

        for load in args.loads:
            point_t0 = time.perf_counter()
            iat = float(params_m.mean_holding_time / max(float(load), 1e-6))
            load_params = dataclasses.replace(
                params_m,
                mean_inter_arrival_time=iat,
                episode_length=args.requests,
            )

            # Compila o simulador batch para estes parâmetros (ou reutiliza cache XLA)
            runner = _make_batch_simulator(load_params, args.requests, policy_fn)

            # Sementes independentes para este ponto
            point_seeds = [random.randint(1, 10_000_000) for _ in range(args.episodes_per_point)]
            keys = jnp.stack([jax.random.PRNGKey(s) for s in point_seeds])

            # Executa na GPU
            final_states = runner(keys)
            jax.block_until_ready(final_states.accepted_count)

            point_elapsed = time.perf_counter() - point_t0
            ep_elapsed = point_elapsed / args.episodes_per_point

            for ep_idx in range(args.episodes_per_point):
                completed_episodes += 1
                seed = point_seeds[ep_idx]

                proc = int(final_states.steps_completed[ep_idx])
                acc = int(final_states.accepted_count[ep_idx])
                blk_res = int(final_states.blocked_resources_count[ep_idx])
                blk_qot = int(final_states.blocked_qot_count[ep_idx])
                rej = int(final_states.rejected_by_agent_count[ep_idx])
                disr = int(final_states.disrupted_count[ep_idx])

                served = max(0, acc - disr)
                blk_rate = 1.0 - (acc / proc) if proc > 0 else 0.0
                served_rate = served / proc if proc > 0 else 0.0
                eff_loss = (proc - served) / proc if proc > 0 else 0.0
                disr_rate = (disr / acc) if acc > 0 else 0.0

                mod_cnts = np.asarray(final_states.modulation_counts[ep_idx])
                mod_64qam, mod_32qam, mod_16qam, mod_8qam, mod_qpsk, mod_bpsk = [int(mod_cnts[m]) for m in range(6)]
                se_total = sum(int(mod_cnts[m]) * int(params_m.modulation_spectral_efficiency[m]) for m in range(6))
                avg_se = (se_total / acc) if acc > 0 else 0.0

                req_gbps = float(final_states.bit_rate_requested_total[ep_idx])
                prov_gbps = float(final_states.bit_rate_provisioned_total[ep_idx])
                bbp = 1.0 - (prov_gbps / req_gbps) if req_gbps > 0.0 else 0.0

                blk_res_rate = blk_res / proc if proc > 0 else 0.0
                blk_qot_rate = blk_qot / proc if proc > 0 else 0.0
                tot_blk = blk_res + blk_qot
                pct_res = (blk_res / tot_blk * 100.0) if tot_blk > 0 else 0.0
                pct_qot = (blk_qot / tot_blk * 100.0) if tot_blk > 0 else 0.0

                occ_arr = np.asarray(final_states.link_slot_occupancy[ep_idx])
                avg_occ = float(np.mean(occ_arr))
                max_occ = float(np.max(np.mean(occ_arr, axis=-1)))

                active_end = int(np.sum(np.asarray(final_states.services_active[ep_idx])))

                p_cnts = np.asarray(final_states.path_counts[ep_idx])
                k0 = int(p_cnts[0]) if len(p_cnts) > 0 else 0
                k1 = int(p_cnts[1]) if len(p_cnts) > 1 else 0
                k2 = int(p_cnts[2]) if len(p_cnts) > 2 else 0
                k0_pct = (k0 / acc * 100.0) if acc > 0 else 0.0
                k1_pct = (k1 / acc * 100.0) if acc > 0 else 0.0
                k2_pct = (k2 / acc * 100.0) if acc > 0 else 0.0

                avg_margin_db = float(final_states.total_osnr_margin_db[ep_idx]) / max(acc, 1)
                avg_slots = float(final_states.total_slots_allocated[ep_idx]) / max(acc, 1)
                avg_init_slot = float(final_states.total_initial_slot[ep_idx]) / max(acc, 1)

                res_dict = {
                    "policy": heuristic_name.replace(" ", "_"),
                    "topology_id": "nobel-eu",
                    "load": float(load),
                    "margin": float(margin),
                    "seed_base": seed,
                    "episode_index": ep_idx,
                    "episode_seed": seed,
                    "steps_requested": args.requests,
                    "processed": proc,
                    "accepted": acc,
                    "served": served,
                    "blocking_rate": blk_rate,
                    "served_rate": served_rate,
                    "effective_loss_rate": eff_loss,
                    "blocked_resources": blk_res,
                    "blocked_qot": blk_qot,
                    "rejected_by_agent": rej,
                    "disrupted": disr,
                    "dropped_qot": disr,
                    "disruption_rate": disr_rate,
                    "mod_bpsk": mod_bpsk,
                    "mod_qpsk": mod_qpsk,
                    "mod_8qam": mod_8qam,
                    "mod_16qam": mod_16qam,
                    "mod_32qam": mod_32qam,
                    "mod_64qam": mod_64qam,
                    "avg_spectral_efficiency": avg_se,
                    "elapsed_s": ep_elapsed,
                    "bit_rate_requested_gbps": req_gbps,
                    "bit_rate_provisioned_gbps": prov_gbps,
                    "bandwidth_blocking_rate": bbp,
                    "blocked_resources_rate": blk_res_rate,
                    "blocked_qot_rate": blk_qot_rate,
                    "pct_blocked_due_to_resources": pct_res,
                    "pct_blocked_due_to_qot": pct_qot,
                    "avg_network_occupancy": avg_occ,
                    "max_link_occupancy": max_occ,
                    "active_services_at_end": active_end,
                    "k0_count": k0,
                    "k1_count": k1,
                    "k2_count": k2,
                    "k0_pct": k0_pct,
                    "k1_pct": k1_pct,
                    "k2_pct": k2_pct,
                    "avg_osnr_margin_db": avg_margin_db,
                    "avg_fragmentation_shannon_entropy": 0.0,
                    "avg_fragmentation_route_cuts": 0.0,
                    "avg_fragmentation_route_rss": 0.0,
                    "avg_slots_per_service": avg_slots,
                    "avg_initial_slot_index": avg_init_slot,
                }

                results.append(res_dict)
                ep_writer.writerow({k: res_dict[k] for k in EPISODES_FIELDNAMES if k in res_dict})
                ep_file.flush()
                net_writer.writerow({k: res_dict[k] for k in NETWORK_METRICS_FIELDNAMES if k in res_dict})
                net_file.flush()

                update_progress_file(
                    output_dir=output_dir,
                    completed=completed_episodes,
                    total=total_tasks,
                    start_time=start_time,
                    last_res=res_dict,
                    heuristic_name=heuristic_name,
                )

            total_elapsed = time.perf_counter() - start_time
            print(
                f"[{completed_episodes:3d}/{total_tasks:3d}] "
                f"Margin {margin:3.1f} dB | Load {load:5.1f} Erl | "
                f"Blk: {blk_rate*100:5.2f}% | Disr: {disr:3d} | "
                f"Point time: {point_elapsed:5.2f}s ({point_elapsed/args.episodes_per_point:.2f}s/ep) | "
                f"Elapsed: {int(total_elapsed//60)}m {int(total_elapsed%60)}s"
            )

    ep_file.close()
    net_file.close()

    total_elapsed = time.perf_counter() - start_time
    end_dt = datetime.now()

    # Gera summary.csv e parametros_simulacao.txt
    summary_rows = build_summary_rows(results)
    summary_csv = output_dir / "summary.csv"
    with open(summary_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    params_file = write_parameters_file(
        output_dir=output_dir,
        heuristic_name=heuristic_name,
        start_dt=start_dt,
        end_dt=end_dt,
        total_elapsed_s=total_elapsed,
        loads=args.loads,
        margins=args.margins,
        requests_per_episode=args.requests,
        episodes_per_point=args.episodes_per_point,
        results=results,
    )

    minutes = int(total_elapsed // 60)
    seconds = total_elapsed % 60
    print("\n" + "=" * 80)
    print(f"  [SUCESSO] {total_tasks} episódios concluídos em {minutes}min {seconds:.1f}s!")
    print("=" * 80)
    print(f"  Diretório dos Resultados  : {output_dir}")
    print(f"   * CSV Episódios          : {episodes_csv.name}")
    print(f"   * CSV Métricas de Rede   : {network_metrics_csv.name}")
    print(f"   * CSV Resumo Consolidado : {summary_csv.name}")
    print(f"   * Parâmetros             : {params_file.name}")
    print(f"   * Progresso              : progresso.txt")
    print("=" * 80)


if __name__ == "__main__":
    main()
