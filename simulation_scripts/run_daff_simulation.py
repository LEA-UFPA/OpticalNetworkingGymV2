from __future__ import annotations

"""
run_daff_simulation.py
======================
Script dedicado para execução de simulações em larga escala da heurística DAFF Relaxada / FFQoTA Otimizada.

Parâmetros configurados:
  - Heurística                 : DAFF Relaxada / FFQoTA Otimizada (select_ff_qota_optimized_action)
  - Topologia                  : Nobel-EU (28 nós, 41 enlaces bidirecionais / 82 links)
  - K-Caminhos (k-SP)          : 3 caminhos pré-computados
  - Recursos de Espectro       : 320 slots flexíveis de 12.5 GHz por enlace (4.0 THz Banda C)
  - Modulações (6 formatos)    : BPSK, QPSK, 8QAM, 16QAM, 32QAM, 64QAM
  - Cargas de Tráfego (Erlangs): 100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 450.0 (8 cargas)
  - Margens de OSNR (dB)       : 0.0, 1.0, 2.0, 3.0 (4 margens)
  - Episódios por Ponto        : 30 repetições com sementes aleatórias independentes
  - Total de Simulações        : 960 episódios (32 pontos x 30 repetições)
  - Requisições por Episódio   : 100.000 requisições
  - Volume Total de Tráfego    : 96.000.000 de conexões
  - Modelo QoT                 : ASE+NLI (Disrupções ativas: measure=True, drop=True)

Regras de Armazenamento e Saída:
  - Diretório raiz: results/
  - Subpasta      : daff_DD-MM-YYYY_HHhMM/
  - Arquivos gerados:
      * episodes.csv             (gravação incremental em tempo real de cada episódio)
      * summary.csv              (médias e consolidação estatística por ponto da grade)
      * parametros_simulacao.txt (relatório completo de parâmetros e tabela das 960 sementes)
      * progresso.txt            (arquivo de status em tempo real atualizado a cada episódio)
      * plots/                   (pasta reservada para os gráficos futuros)
"""

import argparse
import csv
import multiprocessing
import random
import statistics
from datetime import datetime
from pathlib import Path
import sys
import time
from typing import Callable

try:
    from tqdm import tqdm
except ImportError:
    class tqdm:  # type: ignore[no-redef]
        def __init__(self, iterable, total=None, desc="", unit="", **kwargs):
            self.iterable = iterable
            self.total = total
            self.desc = desc
            self.n = 0

        def __iter__(self):
            for item in self.iterable:
                self.n += 1
                if self.total:
                    print(f"[{self.desc}] {self.n}/{self.total} ({self.n/self.total*100:.1f}%)")
                else:
                    print(f"[{self.desc}] {self.n}")
                yield item

        def set_postfix_str(self, s="", refresh=True):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
from optical_networking_gym_v2 import ScenarioConfig, make_env, get_modulations, BUILTIN_TOPOLOGY_DIR
from optical_networking_gym_v2.utils.experiment_utils import DEFAULT_MODULATION_NAMES
from optical_networking_gym_v2.heuristics.runtime_heuristics_test import select_ff_qota_optimized_action

try:
    from optical_networking_gym_v2.utils.drive_sync import sync_results_to_drive
    HAS_DRIVE_SYNC = True
except ImportError:
    HAS_DRIVE_SYNC = False

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_ROOT_DIR = PROJECT_ROOT / "results"

DEFAULT_LOADS = [100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 450.0]
DEFAULT_MARGINS = [0.0, 1.0, 2.0, 3.0]
DEFAULT_EPISODE_LENGTH = 100000
DEFAULT_EPISODES_PER_POINT = 30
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


def build_scenario(
    load: float,
    margin: float,
    seed: int,
    episode_length: int = DEFAULT_EPISODE_LENGTH,
) -> ScenarioConfig:
    return ScenarioConfig(
        scenario_id=f"nobel-eu_daff_load{int(load) if float(load).is_integer() else load}_margin{margin:g}_seed{seed}",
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
        seed=seed,
    )


def run_single_simulation(task_args: tuple[float, float, int, int, int]) -> dict:
    load, margin, seed, episode_index, episode_length = task_args

    scenario = build_scenario(load=load, margin=margin, seed=seed, episode_length=episode_length)
    env = make_env(config=scenario)
    _, info = env.reset(seed=seed)

    start_time = time.perf_counter()
    k_path_counts = [0, 0, 0]
    total_osnr_margin_db = 0.0
    total_entropy = 0.0
    total_route_cuts = 0.0
    total_route_rss = 0.0
    total_initial_slot = 0
    total_slots_allocated = 0

    while True:
        action = int(select_ff_qota_optimized_action(env))
        _, _, terminated, truncated, info = env.step(action)
        if info.get("accepted", False):
            p_idx = info.get("chosen_path_index")
            if p_idx is not None and 0 <= p_idx < 3:
                k_path_counts[p_idx] += 1
            c_slot = info.get("chosen_slot")
            if c_slot is not None:
                total_initial_slot += int(c_slot)
            num_slots = info.get("service_num_slots")
            if num_slots is not None:
                total_slots_allocated += int(num_slots)
            osnr = float(info.get("osnr", 0.0))
            osnr_req = float(info.get("osnr_req", 0.0))
            if osnr > 0.0 and osnr_req > 0.0:
                total_osnr_margin_db += (osnr - osnr_req)
            total_entropy += float(info.get("fragmentation_shannon_entropy", 0.0))
            total_route_cuts += float(info.get("fragmentation_route_cuts", 0.0))
            total_route_rss += float(info.get("fragmentation_route_rss", 0.0))
        if terminated or truncated:
            break

    elapsed = time.perf_counter() - start_time
    stats = env.simulator.statistics.snapshot()
    slot_alloc = env.simulator.state.slot_allocation

    processed = int(stats.episode_services_processed)
    served = int(stats.episode_services_served)
    eff_loss = (processed - served) / processed if processed > 0 else 0.0

    accepted = int(stats.episode_services_accepted)
    mod_hist = dict(stats.episode_modulation_histogram) if hasattr(stats, "episode_modulation_histogram") else {}
    mod_bpsk = int(mod_hist.get(1, 0))
    mod_qpsk = int(mod_hist.get(2, 0))
    mod_8qam = int(mod_hist.get(3, 0))
    mod_16qam = int(mod_hist.get(4, 0))
    mod_32qam = int(mod_hist.get(5, 0))
    mod_64qam = int(mod_hist.get(6, 0))

    total_spectral_bits = (
        1 * mod_bpsk
        + 2 * mod_qpsk
        + 3 * mod_8qam
        + 4 * mod_16qam
        + 5 * mod_32qam
        + 6 * mod_64qam
    )
    avg_se = (total_spectral_bits / accepted) if accepted > 0 else 0.0

    avg_net_occ = float(np.count_nonzero(slot_alloc != -1)) / slot_alloc.size
    max_lnk_occ = float(np.max(np.count_nonzero(slot_alloc != -1, axis=1))) / scenario.num_spectrum_resources
    active_at_end = len(env.simulator.state.active_services_by_id)

    blk_res = int(stats.episode_services_blocked_resources)
    blk_qot = int(stats.episode_services_blocked_qot)
    blk_agent = int(stats.episode_services_rejected_by_agent)
    tot_blocked = blk_res + blk_qot + blk_agent

    br_req = float(stats.episode_bit_rate_requested)
    br_prov = float(stats.episode_bit_rate_provisioned)
    bbp = float((br_req - br_prov) / br_req) if br_req > 0 else 0.0

    k0 = k_path_counts[0]
    k1 = k_path_counts[1]
    k2 = k_path_counts[2]

    return {
        "policy": "DAFF_Relaxada",
        "topology_id": scenario.topology_id,
        "load": float(load),
        "margin": float(margin),
        "seed_base": int(seed),
        "episode_index": int(episode_index),
        "episode_seed": int(seed),
        "steps_requested": int(episode_length),
        "processed": processed,
        "accepted": accepted,
        "served": served,
        "blocking_rate": float(stats.episode_service_blocking_rate),
        "served_rate": float(stats.episode_service_served_rate),
        "effective_loss_rate": float(eff_loss),
        "blocked_resources": blk_res,
        "blocked_qot": blk_qot,
        "rejected_by_agent": blk_agent,
        "disrupted": int(stats.episode_disrupted_services),
        "dropped_qot": int(stats.episode_services_dropped_qot),
        "disruption_rate": float(stats.episode_disrupted_services_rate),
        "mod_bpsk": mod_bpsk,
        "mod_qpsk": mod_qpsk,
        "mod_8qam": mod_8qam,
        "mod_16qam": mod_16qam,
        "mod_32qam": mod_32qam,
        "mod_64qam": mod_64qam,
        "avg_spectral_efficiency": float(avg_se),
        "elapsed_s": float(elapsed),
        "bit_rate_requested_gbps": br_req,
        "bit_rate_provisioned_gbps": br_prov,
        "bandwidth_blocking_rate": bbp,
        "blocked_resources_rate": (blk_res / processed) if processed > 0 else 0.0,
        "blocked_qot_rate": (blk_qot / processed) if processed > 0 else 0.0,
        "pct_blocked_due_to_resources": (blk_res / tot_blocked * 100.0) if tot_blocked > 0 else 0.0,
        "pct_blocked_due_to_qot": (blk_qot / tot_blocked * 100.0) if tot_blocked > 0 else 0.0,
        "avg_network_occupancy": float(avg_net_occ),
        "max_link_occupancy": float(max_lnk_occ),
        "active_services_at_end": int(active_at_end),
        "k0_count": k0,
        "k1_count": k1,
        "k2_count": k2,
        "k0_pct": (k0 / accepted * 100.0) if accepted > 0 else 0.0,
        "k1_pct": (k1 / accepted * 100.0) if accepted > 0 else 0.0,
        "k2_pct": (k2 / accepted * 100.0) if accepted > 0 else 0.0,
        "avg_osnr_margin_db": (total_osnr_margin_db / accepted) if accepted > 0 else 0.0,
        "avg_fragmentation_shannon_entropy": (total_entropy / accepted) if accepted > 0 else 0.0,
        "avg_fragmentation_route_cuts": (total_route_cuts / accepted) if accepted > 0 else 0.0,
        "avg_fragmentation_route_rss": (total_route_rss / accepted) if accepted > 0 else 0.0,
        "avg_slots_per_service": (total_slots_allocated / accepted) if accepted > 0 else 0.0,
        "avg_initial_slot_index": (total_initial_slot / accepted) if accepted > 0 else 0.0,
    }


def write_parameters_file(
    output_dir: Path,
    *,
    heuristic_name: str,
    start_dt: datetime,
    end_dt: datetime,
    total_elapsed_s: float,
    num_cpus: int,
    loads: list[float],
    margins: list[float],
    requests_per_episode: int,
    episodes_per_point: int,
    results: list[dict],
) -> Path:
    params_file = output_dir / "parametros_simulacao.txt"

    minutes = int(total_elapsed_s // 60)
    seconds = total_elapsed_s % 60
    total_tasks = len(results)
    total_requests = total_tasks * requests_per_episode

    lines = [
        "=" * 80,
        "RELATÓRIO DE PARÂMETROS E CONFIGURAÇÃO DA SIMULAÇÃO",
        "OpticalNetworkingGymV2",
        "=" * 80,
        "",
        "--------------------------------------------------------------------------------",
        "1. IDENTIFICAÇÃO E EXECUÇÃO",
        "--------------------------------------------------------------------------------",
        f"Heurística Simulada       : {heuristic_name}",
        f"Função / Implementação    : select_ff_qota_optimized_action (runtime_heuristics_test.py)",
        f"Data e Hora de Início     : {start_dt.strftime('%d/%m/%Y %H:%M:%S')}",
        f"Data e Hora de Término    : {end_dt.strftime('%d/%m/%Y %H:%M:%S')}",
        f"Tempo Total de Execução   : {minutes}min {seconds:.2f}s ({total_elapsed_s:.2f} segundos)",
        f"Processos Paralelos (CPUs): {num_cpus}",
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
        f"Modulações Consideradas   : {MODULATIONS_TO_CONSIDER} formatos",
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


def update_progress_file(output_dir: Path, completed: int, total: int, start_time: float, last_res: dict) -> None:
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
        "PROGRESSO DA SIMULACAO EM TEMPO REAL - DAFF (FFQoTA OTIMIZADA)",
        "================================================================================",
        f"Status Atual     : [{bar}] {pct:6.2f}% ({completed}/{total} episodios)",
        f"Tempo Decorrido  : {elapsed_str}",
        f"Tempo Restante   : {rem_str} (estimado)",
        f"Vazao Atual      : {rate:.3f} episodios/s (~{rate * last_res.get('steps_requested', 100000):.0f} reqs/s)",
        "--------------------------------------------------------------------------------",
        "Ultimo Episodio Concluido:",
        f"  - Carga / Margem     : {last_res['load']:.1f} Erlangs / {last_res['margin']:.1f} dB",
        f"  - Semente            : {last_res['seed_base']}",
        f"  - Bloqueio Req / BBP : {last_res['blocking_rate'] * 100:.2f}% / {last_res.get('bandwidth_blocking_rate', 0.0) * 100:.2f}%",
        f"  - Taxa de Atendimento: {last_res['served_rate'] * 100:.2f}%",
        f"  - Quedas/Disrupcoes  : {last_res['disrupted']} ({last_res['disruption_rate'] * 100:.3f}%)",
        f"  - Ocupacao Rede/Max  : {last_res.get('avg_network_occupancy', 0.0) * 100:.1f}% / {last_res.get('max_link_occupancy', 0.0) * 100:.1f}%",
        f"  - Modulacoes (64/32/16/8QAM/QPSK/BPSK): {last_res.get('mod_64qam', 0)} / {last_res.get('mod_32qam', 0)} / {last_res.get('mod_16qam', 0)} / {last_res.get('mod_8qam', 0)} / {last_res.get('mod_qpsk', 0)} / {last_res.get('mod_bpsk', 0)} (SE medio: {last_res.get('avg_spectral_efficiency', 0.0):.2f} b/s/Hz)",
        f"  - Tempo do Episodio  : {last_res['elapsed_s']:.1f}s",
        "================================================================================",
    ]
    with open(prog_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def save_final_reports(
    results: list[dict],
    output_dir: Path,
    *,
    heuristic_name: str,
    start_dt: datetime,
    end_dt: datetime,
    total_elapsed_s: float,
    num_cpus: int,
    loads: list[float],
    margins: list[float],
    requests_per_episode: int,
    episodes_per_point: int,
) -> tuple[Path, Path, Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    episodes_csv = output_dir / "episodes.csv"
    network_metrics_csv = output_dir / "network_metrics.csv"
    summary_csv = output_dir / "summary.csv"

    # Reescrever episodes.csv ordenado
    results.sort(key=lambda x: (x["load"], x["margin"], x["episode_index"]))
    with open(episodes_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EPISODES_FIELDNAMES)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in EPISODES_FIELDNAMES if k in r})

    # Gravar network_metrics.csv ordenado
    with open(network_metrics_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=NETWORK_METRICS_FIELDNAMES)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in NETWORK_METRICS_FIELDNAMES if k in r})

    # Gerar e gravar summary.csv consolidado
    summary_rows = build_summary_rows(results)
    summary_fieldnames = list(summary_rows[0].keys())
    with open(summary_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    params_file = write_parameters_file(
        output_dir=output_dir,
        heuristic_name=heuristic_name,
        start_dt=start_dt,
        end_dt=end_dt,
        total_elapsed_s=total_elapsed_s,
        num_cpus=num_cpus,
        loads=loads,
        margins=margins,
        requests_per_episode=requests_per_episode,
        episodes_per_point=episodes_per_point,
        results=results,
    )

    return episodes_csv, network_metrics_csv, summary_csv, params_file, plots_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Executa simulações da heurística DAFF Relaxada / FFQoTA Otimizada em larga escala."
    )
    parser.add_argument(
        "--loads",
        nargs="+",
        type=float,
        default=DEFAULT_LOADS,
        help="Cargas de tráfego em Erlangs.",
    )
    parser.add_argument(
        "--margins",
        nargs="+",
        type=float,
        default=DEFAULT_MARGINS,
        help="Margens de OSNR em dB.",
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=DEFAULT_EPISODE_LENGTH,
        help=f"Número de requisições por episódio (padrão: {DEFAULT_EPISODE_LENGTH}).",
    )
    parser.add_argument(
        "--episodes-per-point",
        type=int,
        default=DEFAULT_EPISODES_PER_POINT,
        help=f"Número de episódios por ponto da grade (padrão: {DEFAULT_EPISODES_PER_POINT}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Número de processos paralelos (padrão: todos os núcleos disponíveis).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Diretório customizado de saída (se não informado, cria results/daff_data_hora_min).",
    )
    parser.add_argument(
        "--drive-dir",
        type=Path,
        default=None,
        help="Diretório raiz de destino no Google Drive para espelhamento automático.",
    )
    parser.add_argument(
        "--no-drive-sync",
        action="store_true",
        default=False,
        help="Desativa a sincronização automática com o Google Drive.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start_dt = datetime.now()

    # Formatar nome da pasta: results/daff_DD-MM-YYYY_HHhMM
    if args.output_dir is not None:
        output_dir: Path = args.output_dir
    else:
        folder_name = f"daff_{start_dt.strftime('%d-%m-%Y_%Hh%M')}"
        output_dir = RESULTS_ROOT_DIR / folder_name

    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for load in args.loads:
        for margin in args.margins:
            for ep_idx in range(args.episodes_per_point):
                random_seed = random.randint(1, 10_000_000)
                tasks.append((load, margin, random_seed, ep_idx, args.requests))

    cpu_count = multiprocessing.cpu_count()
    num_cpus = args.workers if args.workers is not None else min(cpu_count, len(tasks))

    print("=" * 80)
    print("  SIMULACAO EM LARGA ESCALA DA HEURISTICA DAFF RELAXADA (FFQoTA OTIMIZADA)")
    print("=" * 80)
    print(f"  CPUs detectadas           : {cpu_count}")
    print(f"  Processos paralelos       : {num_cpus}")
    print(f"  Heuristica                : DAFF Relaxada / FFQoTA Otimizada")
    print(f"  Requisicoes por episodio  : {args.requests:,}")
    print(f"  Episodios por ponto       : {args.episodes_per_point}")
    print(f"  Sementes (Seeds)          : Aleatorias (1 por simulacao)")
    print(f"  Cargas (Erlangs)          : {args.loads}")
    print(f"  Margens (dB)              : {args.margins}")
    print(f"  Total de simulacoes       : {len(tasks)} episodios")
    print(f"  Total de requisicoes      : {len(tasks) * args.requests:,}")
    print(f"  Modelo QoT                : ASE+NLI (Disrupcoes ativadas)")
    print(f"  Diretorio da Simulacao    : {output_dir}")
    print("=" * 80)

    start_time = time.perf_counter()
    results = []
    episodes_csv = output_dir / "episodes.csv"
    network_metrics_csv = output_dir / "network_metrics.csv"
    ep_file = open(episodes_csv, "w", encoding="utf-8", newline="")
    net_file = open(network_metrics_csv, "w", encoding="utf-8", newline="")
    ep_writer = csv.DictWriter(ep_file, fieldnames=EPISODES_FIELDNAMES)
    ep_writer.writeheader()
    net_writer = csv.DictWriter(net_file, fieldnames=NETWORK_METRICS_FIELDNAMES)
    net_writer.writeheader()

    with multiprocessing.Pool(processes=num_cpus) as pool:
        results_iter = pool.imap_unordered(run_single_simulation, tasks)
        with tqdm(
            results_iter,
            total=len(tasks),
            desc="Simulando DAFF",
            unit="ep",
            bar_format="{desc}: {percentage:5.1f}% |{bar:35}| [{n_fmt}/{total_fmt}, {elapsed}<{remaining}, {rate_fmt}] {postfix}",
            ncols=110,
            dynamic_ncols=False,
        ) as pbar:
            for completed_count, res in enumerate(pbar, 1):
                results.append(res)
                ep_writer.writerow({k: res[k] for k in EPISODES_FIELDNAMES if k in res})
                ep_file.flush()
                net_writer.writerow({k: res[k] for k in NETWORK_METRICS_FIELDNAMES if k in res})
                net_file.flush()

                pbar.set_postfix_str(
                    f"L{res['load']:.0f}|M{res['margin']:.0f}|Blk:{res['blocking_rate']*100:.1f}%|BBP:{res.get('bandwidth_blocking_rate', 0.0)*100:.1f}%|Quedas:{res['disrupted']}",
                    refresh=True,
                )

                update_progress_file(
                    output_dir=output_dir,
                    completed=completed_count,
                    total=len(tasks),
                    start_time=start_time,
                    last_res=res,
                )
    ep_file.close()
    net_file.close()

    elapsed = time.perf_counter() - start_time
    end_dt = datetime.now()
    minutes = int(elapsed // 60)
    seconds = elapsed % 60

    episodes_csv, network_metrics_csv, summary_csv, params_file, _ = save_final_reports(
        results=results,
        output_dir=output_dir,
        heuristic_name="DAFF Relaxada (FFQoTA Otimizada)",
        start_dt=start_dt,
        end_dt=end_dt,
        total_elapsed_s=elapsed,
        num_cpus=num_cpus,
        loads=args.loads,
        margins=args.margins,
        requests_per_episode=args.requests,
        episodes_per_point=args.episodes_per_point,
    )

    print("\n" + "=" * 80)
    print(f"  [OK] {len(tasks)} episodios de DAFF concluidos em {minutes}min {seconds:.1f}s")
    print("=" * 80)
    print(f"  Pasta da simulacao criada : {output_dir}")
    print(f"   * CSV Episodios          : {episodes_csv.name}")
    print(f"   * CSV Metricas de Rede   : {network_metrics_csv.name}")
    print(f"   * CSV Resumo Consolidado : {summary_csv.name}")
    print(f"   * Arquivo de Parametros  : {params_file.name}")
    print(f"   * Arquivo de Progresso   : progresso.txt")
    print(f"   * Pasta de Plots         : {plots_dir.name}/")
    print("=" * 80)

    # Sincronização automática para o Google Drive se disponível
    if HAS_DRIVE_SYNC and not args.no_drive_sync:
        sync_results_to_drive(output_dir, drive_dest_dir=args.drive_dir)
    print()


if __name__ == "__main__":
    main()
