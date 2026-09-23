from __future__ import annotations

"""
run_heuristics_simulation.py
============================
Script dedicado para estudos de simulação com a heurística FIRST FIT (Baseline).

Regras de Armazenamento e Saída:
  - Diretório raiz: results/
  - Subpasta: first_fit_DD-MM-YYYY_HHhMM
  - Arquivos gerados:
      * episodes.csv             (resultados detalhados por episódio)
      * summary.csv              (resumo consolidado por ponto de simulação)
      * parametros_simulacao.txt (relatório detalhado com todos os parâmetros utilizados)
      * plots/                   (pasta reservada para os gráficos)

Parâmetros configurados:
  - Heurística: First Fit (select_first_fit_action)
  - Topologia: Nobel-EU (28 nós, 41 enlaces bidirecionais)
  - Cargas (Erlangs): 100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 450.0, 500.0 (9 cargas)
  - Margens de OSNR (dB): 0.0, 1.0, 2.0, 3.0 (4 margens)
  - Total de simulações: 36 episódios
  - Requisições por episódio: 10.000 (total de 360.000 requisições)
  - Sementes: Aleatórias por execução (rastreadas no CSV e no TXT)
  - Modelo QoT: ASE+NLI completo com disrupção ativa
"""

import argparse
import csv
import multiprocessing
import random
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

from optical_networking_gym_v2 import ScenarioConfig, make_env, get_modulations, BUILTIN_TOPOLOGY_DIR
from optical_networking_gym_v2.utils.experiment_utils import DEFAULT_MODULATION_NAMES
from optical_networking_gym_v2.utils.drive_sync import sync_results_to_drive
from optical_networking_gym_v2.heuristics.masked_heuristics import select_first_fit_action


SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_ROOT_DIR = PROJECT_ROOT / "results"

DEFAULT_LOADS = [100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 450.0]
DEFAULT_MARGINS = [0.0, 1.0, 2.0, 3.0]
DEFAULT_EPISODE_LENGTH = 100000
MODULATIONS_TO_CONSIDER = 6


def build_scenario(
    load: float,
    margin: float,
    seed: int,
    episode_length: int = DEFAULT_EPISODE_LENGTH,
) -> ScenarioConfig:
    return ScenarioConfig(
        scenario_id=f"nobel-eu_ff_load{int(load) if float(load).is_integer() else load}_margin{margin:g}_seed{seed}",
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
        seed=seed,
    )


def run_single_simulation(task_args: tuple[float, float, int, int, int]) -> dict:
    load, margin, seed, episode_index, episode_length = task_args

    scenario = build_scenario(load=load, margin=margin, seed=seed, episode_length=episode_length)
    env = make_env(config=scenario)
    _, info = env.reset(seed=seed)

    start_time = time.perf_counter()
    while True:
        mask = info["mask"] if "mask" in info and info["mask"] is not None else env.action_masks()
        action = int(select_first_fit_action(mask))
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break

    elapsed = time.perf_counter() - start_time
    stats = env.simulator.statistics.snapshot()

    processed = int(stats.episode_services_processed)
    served = int(stats.episode_services_served)
    eff_loss = (processed - served) / processed if processed > 0 else 0.0

    # Histograma de modulações utilizadas nas conexões aceitas
    # SE 1=BPSK, 2=QPSK, 3=8QAM, 4=16QAM, 5=32QAM, 6=64QAM
    mod_hist = dict(stats.episode_modulation_histogram) if hasattr(stats, "episode_modulation_histogram") else {}
    mod_bpsk = int(mod_hist.get(1, 0))
    mod_qpsk = int(mod_hist.get(2, 0))
    mod_8qam = int(mod_hist.get(3, 0))
    mod_16qam = int(mod_hist.get(4, 0))
    mod_32qam = int(mod_hist.get(5, 0))
    mod_64qam = int(mod_hist.get(6, 0))

    accepted = int(stats.episode_services_accepted)
    total_spectral_bits = (
        1 * mod_bpsk
        + 2 * mod_qpsk
        + 3 * mod_8qam
        + 4 * mod_16qam
        + 5 * mod_32qam
        + 6 * mod_64qam
    )
    avg_se = (total_spectral_bits / accepted) if accepted > 0 else 0.0

    return {
        "policy": "First_Fit",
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
        "blocked_resources": int(stats.episode_services_blocked_resources),
        "blocked_qot": int(stats.episode_services_blocked_qot),
        "rejected_by_agent": int(stats.episode_services_rejected_by_agent),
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
        f"Função / Implementação    : select_first_fit_action (masked_heuristics.py)",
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
        "  - episodes.csv             : Métricas detalhadas de cada episódio simulado",
        "  - summary.csv              : Resumo estatístico consolidado por ponto de simulação",
        "  - parametros_simulacao.txt : Este relatório com documentação completa dos parâmetros",
        "  - plots/                   : Pasta reservada para os gráficos gerados",
        "=" * 80,
    ])

    with open(params_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return params_file


def save_results(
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
) -> tuple[Path, Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    results.sort(key=lambda x: (x["load"], x["margin"], x["episode_index"]))

    episodes_csv = output_dir / "episodes.csv"
    summary_csv = output_dir / "summary.csv"

    fieldnames = list(results[0].keys())

    with open(episodes_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    with open(summary_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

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

    return episodes_csv, summary_csv, params_file, plots_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Executa simulações da heurística First Fit (Baseline)."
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
        default=30,
        help="Número de episódios por ponto da grade (padrão: 30).",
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
        help="Diretório customizado de saída (se não informado, cria results/first_fit_data_hora_min).",
    )
    parser.add_argument(
        "--drive-dir",
        type=Path,
        default=None,
        help="Caminho personalizado do Google Drive (padrão: G:\\Meu Drive\\results).",
    )
    parser.add_argument(
        "--no-drive-sync",
        action="store_true",
        help="Desativa a sincronização automática para o Google Drive ao término.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start_dt = datetime.now()

    # Formatar nome da pasta: results/first_fit_DD-MM-YYYY_HHhMM
    if args.output_dir is not None:
        output_dir: Path = args.output_dir
    else:
        folder_name = f"first_fit_{start_dt.strftime('%d-%m-%Y_%Hh%M')}"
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

    print("=" * 75)
    print("  SIMULACAO DA HEURISTICA FIRST FIT (BASELINE)")
    print("=" * 75)
    print(f"  CPUs detectadas           : {cpu_count}")
    print(f"  Processos paralelos       : {num_cpus}")
    print(f"  Heuristica                : First Fit (select_first_fit_action)")
    print(f"  Requisicoes por episodio  : {args.requests:,}")
    print(f"  Episodios por ponto       : {args.episodes_per_point}")
    print(f"  Sementes (Seeds)          : Aleatorias (1 por simulacao)")
    print(f"  Cargas (Erlangs)          : {args.loads}")
    print(f"  Margens (dB)              : {args.margins}")
    print(f"  Total de simulacoes       : {len(tasks)} episodios")
    print(f"  Total de requisicoes      : {len(tasks) * args.requests:,}")
    print(f"  Modelo QoT                : ASE+NLI (Disrupcoes ativadas)")
    print(f"  Diretorio da Simulacao    : {output_dir}")
    print("-" * 75)

    start_time = time.perf_counter()
    results = []
    episodes_csv = output_dir / "episodes.csv"
    csv_file = open(episodes_csv, "w", encoding="utf-8", newline="")
    csv_writer = None

    with multiprocessing.Pool(processes=num_cpus) as pool:
        results_iter = pool.imap_unordered(run_single_simulation, tasks)
        with tqdm(
            results_iter,
            total=len(tasks),
            desc="Simulando First Fit",
            unit="sim",
            bar_format="{l_bar}{bar:30}{r_bar}",
            ncols=95,
            dynamic_ncols=False,
        ) as pbar:
            for res in pbar:
                results.append(res)
                if csv_writer is None:
                    csv_writer = csv.DictWriter(csv_file, fieldnames=list(res.keys()))
                    csv_writer.writeheader()
                csv_writer.writerow(res)
                csv_file.flush()
                pbar.set_postfix_str(
                    f"L{res['load']:.0f}|M{res['margin']:.0f}|Blk:{res['blocking_rate']*100:.1f}%|Perda:{res['effective_loss_rate']*100:.1f}%",
                    refresh=True,
                )
    csv_file.close()

    elapsed = time.perf_counter() - start_time
    end_dt = datetime.now()
    minutes = int(elapsed // 60)
    seconds = elapsed % 60

    episodes_csv, summary_csv, params_file, _ = save_results(
        results=results,
        output_dir=output_dir,
        heuristic_name="First Fit",
        start_dt=start_dt,
        end_dt=end_dt,
        total_elapsed_s=elapsed,
        num_cpus=num_cpus,
        loads=args.loads,
        margins=args.margins,
        requests_per_episode=args.requests,
        episodes_per_point=args.episodes_per_point,
    )

    print("\n" + "=" * 75)
    print(f"  [OK] {len(tasks)} episodios de First Fit concluidos em {minutes}min {seconds:.1f}s")
    print("=" * 75)
    print(f"  Pasta da simulacao criada : {output_dir}")
    print(f"   * CSV Episodios          : {episodes_csv.name}")
    print(f"   * CSV Resumo             : {summary_csv.name}")
    print(f"   * Arquivo de Parametros  : {params_file.name}")
    print(f"   * Pasta de Plots         : {plots_dir.name}/")
    print("=" * 75)

    # Sincronização automática para o Google Drive
    if not args.no_drive_sync:
        sync_results_to_drive(output_dir, drive_dest_dir=args.drive_dir)
    print()


if __name__ == "__main__":
    main()

