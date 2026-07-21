"""Gerenciador e exportador de resultados de simulação.

Agrega e processa os dicionários de resultados retornados pelo executor de simulações,
preparando as métricas para renderização gráfica e tabelas da GUI, e exportando em CSV e JSON.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List


class ResultsManager:
    """Gerencia a agregação, formatação e persistência dos dados de simulação.

    Intermedia os dados brutos de simulação para que as visões da interface gráfica
    (tabelas e gráficos) possam consumi-los estruturadamente.
    """

    def __init__(self) -> None:
        self._raw_results: list[dict[str, Any]] = []

    def add_result(self, result: dict[str, Any]) -> None:
        """Adiciona um resultado individual à lista de resultados.

        Parameters
        ----------
        result : dict[str, Any]
            Dicionário contendo as métricas de uma simulação individual.
        """
        self._raw_results.append(result)

    def clear(self) -> None:
        """Limpa todos os resultados armazenados."""
        self._raw_results.clear()

    def set_results(self, results: list[dict[str, Any]]) -> None:
        """Armazena a lista de resultados brutos obtida das simulações.

        Parameters
        ----------
        results : list[dict[str, Any]]
            Lista de dicionários contendo os resultados individuais das simulações.
        """
        self._raw_results = results

    def get_raw_results(self) -> list[dict[str, Any]]:
        """Retorna a lista bruta de resultados.

        Returns
        -------
        list[dict[str, Any]]
            Resultados brutos.
        """
        return self._raw_results

    def get_table_data(self) -> list[dict[str, Any]]:
        """Formata os resultados em uma estrutura plana ideal para QAbstractTableModel.

        Returns
        -------
        list[dict[str, Any]]
            Dicionários simplificados com rótulos amigáveis de estatísticas.
        """
        from optical_networking_gym_v2.gui.models.run_config import HEURISTIC_CATALOG

        heuristic_names = {h.id: h.name for h in HEURISTIC_CATALOG}
        table_rows = []

        for res in self._raw_results:
            heuristic_id = res.get("heuristic_id", "unknown")
            heuristic_name = heuristic_names.get(heuristic_id, heuristic_id)

            if res.get("status") == "error":
                row = {
                    "heuristic": heuristic_name,
                    "load": res.get("load", 0.0),
                    "margin": res.get("margin", 0.0),
                    "status": "Erro",
                    "blocking_rate": "N/A",
                    "served_rate": "N/A",
                    "disrupted_services": "N/A",
                    "time_s": f"{res.get('episode_time_s', 0.0):.2f}s",
                    "error": res.get("error", "Erro interno no processo"),
                }
            else:
                row = {
                    "heuristic": heuristic_name,
                    "load": float(res.get("load", 0.0)),
                    "margin": float(res.get("margin", 0.0)),
                    "status": "Sucesso",
                    "blocking_rate": f"{res.get('service_blocking_rate', 0.0) * 100:.2f}%",
                    "served_rate": f"{res.get('service_served_rate', 0.0) * 100:.2f}%",
                    "disrupted_services": int(res.get("disrupted_services", 0)),
                    "time_s": f"{res.get('episode_time_s', 0.0):.2f}s",
                    "error": "",
                }
            table_rows.append(row)

        return table_rows

    def get_plot_data(self, sweep_param: str = "load") -> dict[str, dict[str, list[float]]]:
        """Agrupa e ordena os dados para plotagem com base no parâmetro de varredura.

        Parameters
        ----------
        sweep_param : str, optional
            O parâmetro associado ao eixo X ('load' ou 'margin'). O padrão é 'load'.

        Returns
        -------
        dict[str, dict[str, list[float]]]
            Estrutura contendo arrays ordenados para cada heurística e métrica correspondente.
            Exemplo:
            {
                "First Fit": {
                    "x": [50.0, 100.0, 150.0],
                    "blocking_rate": [0.01, 0.05, 0.12],
                    "disrupted_services": [0.0, 3.0, 12.0],
                    "time_s": [0.1, 0.25, 0.4]
                }
            }
        """
        from optical_networking_gym_v2.gui.models.run_config import HEURISTIC_CATALOG

        heuristic_names = {h.id: h.name for h in HEURISTIC_CATALOG}
        success_results = [r for r in self._raw_results if r.get("status") == "success"]

        # Agrupamento inicial
        grouped: dict[str, list[dict[str, Any]]] = {}
        for res in success_results:
            heuristic_id = res.get("heuristic_id", "unknown")
            heuristic_name = heuristic_names.get(heuristic_id, heuristic_id)
            if heuristic_name not in grouped:
                grouped[heuristic_name] = []
            grouped[heuristic_name].append(res)

        plot_data = {}
        for heuristic_name, runs in grouped.items():
            # Ordena pelo parâmetro do eixo X (load ou margin) para evitar cruzamento de linhas
            sorted_runs = sorted(runs, key=lambda x: float(x.get(sweep_param, 0.0)))

            x_vals = [float(run.get(sweep_param, 0.0)) for run in sorted_runs]
            blocking_rates = [float(run.get("service_blocking_rate", 0.0)) for run in sorted_runs]
            served_rates = [float(run.get("service_served_rate", 0.0)) for run in sorted_runs]
            disrupted_services = [float(run.get("disrupted_services", 0)) for run in sorted_runs]
            time_spent = [float(run.get("episode_time_s", 0.0)) for run in sorted_runs]

            plot_data[heuristic_name] = {
                "x": x_vals,
                "blocking_rate": blocking_rates,
                "served_rate": served_rates,
                "disrupted_services": disrupted_services,
                "time_s": time_spent,
            }

        return plot_data

    def export_csv(self, file_path: Path) -> None:
        """Persiste os dados de simulação formatados em um arquivo CSV.

        Parameters
        ----------
        file_path : Path
            Caminho do arquivo CSV de saída.
        """
        if not self._raw_results:
            raise ValueError("Não há resultados para exportar.")

        headers = [
            "heuristic_id",
            "load",
            "margin",
            "seed",
            "status",
            "services_processed",
            "services_accepted",
            "services_blocked_resources",
            "services_blocked_qot",
            "disrupted_services",
            "services_dropped_qot",
            "service_blocking_rate",
            "service_served_rate",
            "bit_rate_blocking_rate",
            "episode_time_s",
            "error",
        ]

        with open(file_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            for res in self._raw_results:
                row = {k: res.get(k, "") for k in headers}
                writer.writerow(row)

    def export_json(self, file_path: Path) -> None:
        """Salva a lista completa de dados brutos de simulação em formato JSON.

        Parameters
        ----------
        file_path : Path
            Caminho do arquivo JSON de saída.
        """
        if not self._raw_results:
            raise ValueError("Não há resultados para exportar.")

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self._raw_results, f, indent=2, ensure_ascii=False)
