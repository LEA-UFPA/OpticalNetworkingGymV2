"""Controlador de execução de simulação em paralelo para a GUI.

Gerencia o pool de subprocessos usando a estratégia 'spawn', permitindo
executar simulações heurísticas de forma assíncrona sem travar a interface Qt.
"""

from __future__ import annotations

import multiprocessing
import time
import importlib
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional

from PySide6.QtCore import QObject, Signal, QMutex, QMutexLocker

from optical_networking_gym_v2 import ScenarioConfig, get_modulations, make_env
from optical_networking_gym_v2.contracts.enums import TrafficMode
from optical_networking_gym_v2.gui.models.run_config import RunConfig
from optical_networking_gym_v2.gui.controllers.progress_tracker import ProgressTracker


def _run_single_simulation_task(task_params: dict[str, Any]) -> dict[str, Any]:
    """Executa uma única rodada de simulação em um processo separado (picklable).

    Parameters
    ----------
    task_params : dict[str, Any]
        Parâmetros configurados para a tarefa de simulação.

    Returns
    -------
    dict[str, Any]
        Dicionário contendo as métricas de desempenho e status da rodada.
    """
    start_time = time.time()
    try:
        # Resolve as modulações a partir dos nomes fornecidos
        modulations_list = task_params.get("modulations", ["BPSK", "QPSK", "8QAM", "16QAM", "32QAM", "64QAM"])
        if isinstance(modulations_list, (list, tuple)):
            modulations_str = ",".join(modulations_list)
        else:
            modulations_str = str(modulations_list)
        modulations = get_modulations(modulations_str)

        # Trata o modo de tráfego (Dynamic ou Static)
        traffic_mode_str = task_params.get("traffic_mode", "dynamic")
        traffic_mode = TrafficMode(traffic_mode_str)

        # Instancia as configurações do cenário
        config = ScenarioConfig(
            scenario_id=task_params.get("scenario_id", "gui_run"),
            topology_id=task_params.get("topology_id", "nobel-eu"),
            k_paths=task_params.get("k_paths", 3),
            num_spectrum_resources=task_params.get("num_spectrum_resources", 320),
            episode_length=task_params.get("episode_length", 1000),
            seed=task_params.get("seed"),
            max_span_length_km=task_params.get("max_span_length_km", 100.0),
            default_attenuation_db_per_km=task_params.get("default_attenuation_db_per_km", 0.2),
            default_noise_figure_db=task_params.get("default_noise_figure_db", 4.5),
            traffic_mode=traffic_mode,
            bit_rates=tuple(task_params.get("bit_rates", (10, 40, 100, 400))),
            bit_rate_probabilities=tuple(task_params["bit_rate_probabilities"]) if task_params.get("bit_rate_probabilities") is not None else None,
            load=task_params.get("load", 300.0),
            mean_holding_time=task_params.get("mean_holding_time", 100.0),
            qot_constraint=task_params.get("qot_constraint", "ASE+NLI"),
            margin=task_params.get("margin", 0.0),
            modulations=modulations,
            modulations_to_consider=task_params.get("modulations_to_consider"),
            measure_disruptions=task_params.get("measure_disruptions", False),
            drop_on_disruption=task_params.get("drop_on_disruption", False),
            channel_width=task_params.get("channel_width", 12.5),
            frequency_slot_bandwidth=task_params.get("frequency_slot_bandwidth", 12.5e9),
            launch_power_dbm=task_params.get("launch_power_dbm", 0.0),
        )

        # Inicializa o ambiente do Gym
        env = make_env(config=config)

        # Importa dinamicamente a heurística solicitada
        heuristic_id = task_params.get("heuristic_id", "select_first_fit_action")
        
        import optical_networking_gym_v2.heuristics.masked_heuristics as masked_heur
        import optical_networking_gym_v2.heuristics.runtime_heuristics as runtime_heur

        heuristic_fn = None
        category = "runtime"

        if hasattr(masked_heur, heuristic_id):
            heuristic_fn = getattr(masked_heur, heuristic_id)
            category = "masked"
        elif hasattr(runtime_heur, heuristic_id):
            heuristic_fn = getattr(runtime_heur, heuristic_id)
            category = "runtime"
        else:
            try:
                import optical_networking_gym_v2.heuristics.runtime_heuristics_test as runtime_test
                if hasattr(runtime_test, heuristic_id):
                    heuristic_fn = getattr(runtime_test, heuristic_id)
                    category = "runtime"
            except ImportError:
                pass

        if heuristic_fn is None:
            import optical_networking_gym_v2 as ong
            if hasattr(ong, heuristic_id):
                heuristic_fn = getattr(ong, heuristic_id)
                if "masked" in heuristic_id or heuristic_id in ["select_first_fit_action", "select_random_action"]:
                    category = "masked"
                else:
                    category = "runtime"

        if heuristic_fn is None:
            raise ValueError(f"Heurística com ID '{heuristic_id}' não encontrada nos módulos.")

        # Loop de simulação dos episódios
        episodes = task_params.get("episodes", 1)
        base_seed = task_params.get("seed")

        accumulated_metrics = {
            "services_processed": 0.0,
            "services_accepted": 0.0,
            "services_blocked_resources": 0.0,
            "services_blocked_qot": 0.0,
            "services_rejected_by_agent": 0.0,
            "bit_rate_requested": 0.0,
            "bit_rate_provisioned": 0.0,
            "disrupted_services": 0.0,
            "services_dropped_qot": 0.0,
            "service_blocking_rate": 0.0,
            "service_served_rate": 0.0,
            "bit_rate_blocking_rate": 0.0,
            "disrupted_services_rate": 0.0,
            "episode_time_s": 0.0,
        }

        modulation_histograms = []
        last_slot_allocation_snapshot = None
        episode_seed = base_seed if base_seed is not None else 42

        for ep_idx in range(episodes):
            ep_start_time = time.time()
            # Gera sementes determinísticas para múltiplos episódios
            current_seed = (episode_seed + ep_idx) if episode_seed is not None else None
            _, info = env.reset(seed=current_seed)

            while True:
                if category == "masked":
                    mask = info.get("mask")
                    if mask is None:
                        mask = env.action_masks()
                    action = int(heuristic_fn(mask))
                else:
                    context = env.heuristic_context()
                    action = int(heuristic_fn(context))

                _, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break

            simulator = env.simulator
            if simulator.statistics is None:
                raise RuntimeError("As estatísticas do simulador não estão disponíveis.")

            snapshot = simulator.statistics.snapshot()
            ep_time = time.time() - ep_start_time

            accumulated_metrics["services_processed"] += float(snapshot.episode_services_processed)
            accumulated_metrics["services_accepted"] += float(snapshot.episode_services_accepted)
            accumulated_metrics["services_blocked_resources"] += float(snapshot.episode_services_blocked_resources)
            accumulated_metrics["services_blocked_qot"] += float(snapshot.episode_services_blocked_qot)
            accumulated_metrics["services_rejected_by_agent"] += float(snapshot.episode_services_rejected_by_agent)
            accumulated_metrics["bit_rate_requested"] += float(snapshot.episode_bit_rate_requested)
            accumulated_metrics["bit_rate_provisioned"] += float(snapshot.episode_bit_rate_provisioned)
            accumulated_metrics["disrupted_services"] += float(snapshot.episode_disrupted_services)
            accumulated_metrics["services_dropped_qot"] += float(snapshot.episode_services_dropped_qot)
            accumulated_metrics["service_blocking_rate"] += float(snapshot.episode_service_blocking_rate)
            accumulated_metrics["service_served_rate"] += float(snapshot.episode_service_served_rate)
            accumulated_metrics["bit_rate_blocking_rate"] += float(snapshot.episode_bit_rate_blocking_rate)
            accumulated_metrics["disrupted_services_rate"] += float(snapshot.episode_disrupted_services_rate)
            accumulated_metrics["episode_time_s"] += float(ep_time)

            # Extrai apenas as contagens (counts) do histograma (removendo IDs de modulação de tuplas)
            if snapshot.episode_modulation_histogram:
                counts = [
                    float(item[1]) if isinstance(item, (tuple, list)) else float(item)
                    for item in snapshot.episode_modulation_histogram
                ]
            else:
                counts = [0.0] * 6
            modulation_histograms.append(counts)

            # Captura a alocação de slots do último episódio para visualização na GUI
            if ep_idx == episodes - 1:
                try:
                    state = simulator.state
                    if state is not None and hasattr(state, 'slot_allocation'):
                        import numpy as np
                        last_slot_allocation_snapshot = np.asarray(
                            state.slot_allocation, dtype=np.int32
                        ).tolist()
                except Exception:
                    last_slot_allocation_snapshot = None

        # Calcula as médias
        avg_metrics = {k: v / episodes for k, v in accumulated_metrics.items()}

        avg_mod_hist = []
        if modulation_histograms:
            n_bins = len(modulation_histograms[0])
            for bin_idx in range(n_bins):
                avg_bin = sum(hist[bin_idx] for hist in modulation_histograms) / episodes
                avg_mod_hist.append(avg_bin)

        return {
            "status": "success",
            "load": float(config.load),
            "margin": float(config.margin),
            "heuristic_id": heuristic_id,
            "seed": base_seed,
            "services_processed": int(avg_metrics["services_processed"]),
            "services_accepted": int(avg_metrics["services_accepted"]),
            "services_blocked_resources": int(avg_metrics["services_blocked_resources"]),
            "services_blocked_qot": int(avg_metrics["services_blocked_qot"]),
            "services_rejected_by_agent": int(avg_metrics["services_rejected_by_agent"]),
            "bit_rate_requested": float(avg_metrics["bit_rate_requested"]),
            "bit_rate_provisioned": float(avg_metrics["bit_rate_provisioned"]),
            "disrupted_services": int(avg_metrics["disrupted_services"]),
            "services_dropped_qot": int(avg_metrics["services_dropped_qot"]),
            "service_blocking_rate": float(avg_metrics["service_blocking_rate"]),
            "service_served_rate": float(avg_metrics["service_served_rate"]),
            "bit_rate_blocking_rate": float(avg_metrics["bit_rate_blocking_rate"]),
            "disrupted_services_rate": float(avg_metrics["disrupted_services_rate"]),
            "modulation_histogram": avg_mod_hist,
            "episode_time_s": float(accumulated_metrics["episode_time_s"]),  # tempo total acumulado
            "slot_allocation_snapshot": last_slot_allocation_snapshot,
            "error": None,
        }

    except Exception as e:
        import traceback
        return {
            "status": "error",
            "load": task_params.get("load", 0.0),
            "margin": task_params.get("margin", 0.0),
            "heuristic_id": task_params.get("heuristic_id", "unknown"),
            "seed": task_params.get("seed", 42),
            "services_processed": 0,
            "services_accepted": 0,
            "services_blocked_resources": 0,
            "services_blocked_qot": 0,
            "services_rejected_by_agent": 0,
            "bit_rate_requested": 0.0,
            "bit_rate_provisioned": 0.0,
            "disrupted_services": 0,
            "services_dropped_qot": 0,
            "service_blocking_rate": 1.0,
            "service_served_rate": 0.0,
            "bit_rate_blocking_rate": 1.0,
            "disrupted_services_rate": 0.0,
            "modulation_histogram": [],
            "episode_time_s": time.time() - start_time,
            "error": f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}",
        }


class SimulationRunner(QObject):
    """Controlador que delega e gerencia simulações paralelizadas.

    Utiliza ProcessPoolExecutor para escalonar tarefas e reporta o progresso
    em tempo real através de sinais Qt customizados.
    """

    sweep_started = Signal(int)  # total_tasks
    task_completed = Signal(dict)  # resultado individual
    progress_updated = Signal(int, int, float)  # concluidas, total, eta_seconds
    sweep_finished = Signal(list)  # lista de resultados individuais
    all_completed = sweep_finished  # Alias para compatibilidade com MainWindow
    sweep_cancelled = Signal()
    error_occurred = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._executor: ProcessPoolExecutor | None = None
        self._progress_tracker: ProgressTracker | None = None
        self._active_futures: list[Any] = []
        self._results: list[dict[str, Any]] = []
        self._is_running: bool = False
        self._mutex: QMutex = QMutex()
        self._total_tasks: int = 0
        self._completed_tasks: int = 0

    def start(self, config: RunConfig) -> None:
        """Inicia o sweep de simulações (alias de start_sweep)."""
        self.start_sweep(config)

    def cancel(self) -> None:
        """Cancela o sweep de simulações (alias de cancel_sweep)."""
        self.cancel_sweep()

    def start_sweep(self, config: RunConfig) -> None:
        """Inicia a execução em lote das tarefas de simulação configuradas.

        Parameters
        ----------
        config : RunConfig
            Objeto contendo a configuração completa da varredura.
        """
        QMutexLocker(self._mutex)
        if self._is_running:
            self.error_occurred.emit("Já existe uma varredura de simulações ativa.")
            return

        tasks = config.iter_tasks()
        self._total_tasks = len(tasks)
        if self._total_tasks == 0:
            self.error_occurred.emit("Nenhuma tarefa válida para executar.")
            return

        self._results.clear()
        self._active_futures.clear()
        self._completed_tasks = 0
        self._is_running = True

        self._progress_tracker = ProgressTracker(self._total_tasks)
        self.sweep_started.emit(self._total_tasks)

        num_workers = config.num_workers
        if num_workers is None or num_workers <= 0:
            num_workers = max(1, multiprocessing.cpu_count() - 1)

        ctx = multiprocessing.get_context("spawn")
        self._executor = ProcessPoolExecutor(
            max_workers=num_workers,
            mp_context=ctx
        )

        for task in tasks:
            future = self._executor.submit(_run_single_simulation_task, task)
            future.add_done_callback(self._on_future_done)
            self._active_futures.append(future)

    def _on_future_done(self, future: Any) -> None:
        """Callback executado na conclusão de cada tarefa."""
        self._mutex.lock()
        if not self._is_running:
            self._mutex.unlock()
            return

        if future.cancelled():
            self._mutex.unlock()
            return

        try:
            result = future.result()
        except Exception as e:
            result = {
                "status": "error",
                "load": 0.0,
                "margin": 0.0,
                "heuristic_id": "unknown",
                "seed": 42,
                "error": f"Crash no subprocesso: {str(e)}",
                "episode_time_s": 0.0,
            }

        self._results.append(result)
        self._completed_tasks += 1

        duration = result.get("episode_time_s", 0.0)
        if self._progress_tracker:
            self._progress_tracker.record_task_completion(duration)
            eta = self._progress_tracker.estimate_remaining_time()
        else:
            eta = 0.0

        completed = self._completed_tasks
        total = self._total_tasks
        self._mutex.unlock()

        # Emite os sinais fora da zona de exclusão mútua
        self.task_completed.emit(result)
        self.progress_updated.emit(completed, total, eta)

        if completed >= total:
            self.finish_sweep()

    def finish_sweep(self) -> None:
        """Conclui a varredura ativa coletando os resultados finais."""
        self._mutex.lock()
        if not self._is_running:
            self._mutex.unlock()
            return

        self._is_running = False
        results = list(self._results)
        self._cleanup()
        self._mutex.unlock()

        self.sweep_finished.emit(results)

    def cancel_sweep(self) -> None:
        """Solicita o cancelamento de todas as tarefas da varredura em execução."""
        self._mutex.lock()
        if not self._is_running:
            self._mutex.unlock()
            return

        self._is_running = False

        for future in self._active_futures:
            future.cancel()

        if self._executor:
            self._executor.shutdown(wait=False, cancel_futures=True)

        self._cleanup()
        self._mutex.unlock()

        self.sweep_cancelled.emit()

    def _cleanup(self) -> None:
        """Limpa referências internas aos futuros e executors."""
        self._executor = None
        self._active_futures.clear()
        self._completed_tasks = 0

    def is_running(self) -> bool:
        """Informa se a simulação está ativa."""
        QMutexLocker(self._mutex)
        return self._is_running
