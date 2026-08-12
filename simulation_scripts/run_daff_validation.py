from __future__ import annotations

"""
run_daff_validation.py
======================
Script de VALIDAÇÃO para a heurística DAFF Relaxada (FFQoTA_Otimizada).
Executa os mesmos parâmetros determinísticos para verificação de reprodutibilidade:
  - Topologia: Nobel-EU (28 nós, 41 enlaces)
  - Cargas (Erlangs): 100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 450.0, 500.0 (9 cargas)
  - Margens (dB): 0.0, 1.0, 2.0, 3.0 (4 margens)
  - Total de pontos: 36 simulações
  - Requisições por episódio: 1000
  - Seed: 10 (idêntica para validação)
  - Modelo QoT: ASE+NLI completo (Disrupções ativadas: measure_disruptions=True, drop_on_disruption=True)
  - Saída: Resultados/validacao_daff/
"""

import csv
import json
import multiprocessing
from datetime import datetime
from pathlib import Path
import sys
import time
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optical_networking_gym_v2 import ScenarioConfig, make_env, get_modulations, BUILTIN_TOPOLOGY_DIR
from optical_networking_gym_v2.utils.experiment_utils import DEFAULT_MODULATION_NAMES
from optical_networking_gym_v2.heuristics.runtime_heuristics_test import select_ff_qota_optimized_action

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "Resultados" / "validacao_daff"

LOADS = [100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 450.0, 500.0]
MARGINS = [0.0, 1.0, 2.0, 3.0]
SEED = 10
EPISODE_LENGTH = 1000
MODULATIONS_TO_CONSIDER = 6


def build_scenario(load: float, margin: float) -> ScenarioConfig:
    return ScenarioConfig(
        scenario_id=f"nobel-eu_daff_validation_load{int(load) if float(load).is_integer() else load}_margin{margin:g}_seed{SEED}",
        topology_id="nobel-eu",
        topology_dir=BUILTIN_TOPOLOGY_DIR,
        k_paths=3,
        num_spectrum_resources=320,
        episode_length=EPISODE_LENGTH,
        max_span_length_km=80.0,
        default_attenuation_db_per_km=0.2,
        default_noise_figure_db=4.5,
        bit_rates=(48, 120, 240, 480),
        load=load,
        mean_holding_time=10800.0,
        qot_constraint="ASE+NLI",
        measure_disruptions=True,
        drop_on_disruption=True,
        frequency_start=(3e8 / 1565e-9),
        frequency_slot_bandwidth=12.5e9,
        launch_power_dbm=0.0,
        margin=margin,
        bandwidth=4e12,
        modulations=get_modulations(DEFAULT_MODULATION_NAMES),
        modulations_to_consider=MODULATIONS_TO_CONSIDER,
        seed=SEED,
    )


def run_point_task(task_args: tuple[float, float]) -> dict:
    load, margin = task_args
    scenario = build_scenario(load, margin)
    env = make_env(config=scenario)
    _, info = env.reset(seed=SEED)

    start_time = time.perf_counter()
    while True:
        action = int(select_ff_qota_optimized_action(env, info))
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break

    elapsed = time.perf_counter() - start_time
    stats = env.simulator.statistics.snapshot()

    processed = int(stats.episode_services_processed)
    served = int(stats.episode_services_served)
    eff_loss = (processed - served) / processed if processed > 0 else 0.0

    return {
        "policy": "DAFF_Relaxada_Validacao",
        "threshold_set": "legacy",
        "modulations": "BPSK+QPSK+8QAM+16QAM+32QAM+64QAM",
        "mod_count": MODULATIONS_TO_CONSIDER,
        "load": float(load),
        "margin": float(margin),
        "seed_base": SEED,
        "episode_index": 0,
        "episode_seed": SEED,
        "steps_requested": EPISODE_LENGTH,
        "measure_disruptions": True,
        "drop_on_disruption": True,
        "processed": processed,
        "accepted": int(stats.episode_services_accepted),
        "served": served,
        "blocking_rate": float(stats.episode_service_blocking_rate),
        "served_rate": float(stats.episode_service_served_rate),
        "blocked_resources": int(stats.episode_services_blocked_resources),
        "blocked_qot": int(stats.episode_services_blocked_qot),
        "rejected_by_agent": int(stats.episode_services_rejected_by_agent),
        "disrupted": int(stats.episode_disrupted_services),
        "dropped_qot": int(stats.episode_services_dropped_qot),
        "disruption_rate": float(stats.episode_disrupted_services_rate),
        "effective_loss_rate": float(eff_loss),
        "elapsed_s": float(elapsed),
    }


def build_final_csvs(results: list[dict]) -> None:
    results.sort(key=lambda x: (x["load"], x["margin"]))

    now_str = datetime.now().strftime("%d-%m-%Hh%M")
    episodes_csv_path = OUTPUT_DIR / f"{now_str}-daff-validation-episodes.csv"
    summary_csv_path = OUTPUT_DIR / f"{now_str}-daff-validation-summary.csv"

    fieldnames = list(results[0].keys())

    for csv_path in [episodes_csv_path, summary_csv_path]:
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

    print(f"\nResumos unificados de VALIDAÇÃO gravados em:")
    print(f" - {episodes_csv_path}")
    print(f" - {summary_csv_path}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [(load, margin) for load in LOADS for margin in MARGINS]

    cpu_count = multiprocessing.cpu_count()
    num_cpus = min(cpu_count, len(tasks))
    print("=" * 70)
    print("  SIMULAÇÃO DE VALIDAÇÃO DAFF RELAXADA (SEED 10)")
    print("=" * 70)
    print(f"  Núcleos de CPU detectados : {cpu_count}")
    print(f"  Processos em paralelo     : {num_cpus}")
    print(f"  Heurística                : DAFF Relaxada (FFQoTA_Otimizada)")
    print(f"  Semente (Seed)            : {SEED} (idêntica)")
    print(f"  Cargas (Erlangs)          : {LOADS}")
    print(f"  Margens (dB)              : {MARGINS}")
    print(f"  Total de pontos           : {len(tasks)} simulações")
    print(f"  Modelo QoT                : ASE+NLI (Disrupções ativadas)")
    print(f"  Pasta de Saída            : {OUTPUT_DIR}")
    print("-" * 70)

    start_time = time.perf_counter()
    results = []

    with multiprocessing.Pool(processes=num_cpus) as pool:
        results_iter = pool.imap_unordered(run_point_task, tasks)
        with tqdm(
            results_iter,
            total=len(tasks),
            desc="Validação DAFF",
            unit="sim",
            bar_format="{l_bar}{bar:30}{r_bar}",
            ncols=90,
            dynamic_ncols=False,
        ) as pbar:
            for res in pbar:
                results.append(res)
                pbar.set_postfix_str(f"último: L{res['load']:.0f}-M{res['margin']:.0f}", refresh=True)

    elapsed = time.perf_counter() - start_time
    minutes = int(elapsed // 60)
    seconds = elapsed % 60
    print(f"\n{'=' * 70}")
    print(f"  ✅ {len(tasks)} simulações de validação concluídas em {minutes}min {seconds:.1f}s")
    print(f"{'=' * 70}")
    build_final_csvs(results)


if __name__ == "__main__":
    main()
