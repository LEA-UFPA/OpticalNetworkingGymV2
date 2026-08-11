"""Painel de Execução de Simulações.

Permite configurar o modo de execução (única, varredura de carga, varredura de margem,
grade), ajustar a quantidade de núcleos de processamento (CPU), iniciar/cancelar a
execução em lote e monitorar o progresso em tempo real e saídas por meio de um
console de log e barra de progresso com estimador ETA.
"""

from __future__ import annotations

import multiprocessing
import time
from typing import Callable, Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QComboBox,
    QSlider, QPushButton, QPlainTextEdit, QGroupBox, QSplitter, QFrame,
    QSpinBox
)

from optical_networking_gym_v2.gui.theme import COLORS, FONT_FAMILY, FONT_SIZE_SM
from optical_networking_gym_v2.gui.models.gui_config import GUIState
from optical_networking_gym_v2.gui.models.run_config import RunConfig, RunMode
from optical_networking_gym_v2.gui.controllers.simulation_runner import SimulationRunner
from optical_networking_gym_v2.gui.controllers.results_manager import ResultsManager
from optical_networking_gym_v2.gui.widgets.progress_widget import ProgressWidget


def parse_float_list(text: str) -> list[float]:
    """Converte uma string separada por vírgulas ou espaços em uma lista de floats.

    Raises
    ------
    ValueError
        Se a string contiver valores não numéricos.
    """
    cleaned = text.replace(",", " ")
    parts = cleaned.split()
    if not parts:
        raise ValueError("Lista vazia")
    return [float(p) for p in parts]


class ExecutionPanel(QWidget):
    """Painel da interface responsável por disparar e monitorar as simulações.

    Gerencia o ciclo de vida do SimulationRunner, atualizando o console de log,
    os indicadores de progresso (ProgressWidget) e alimentando o ResultsManager.
    """

    simulation_finished = Signal()  # Emitido quando a varredura é concluída com sucesso
    start_requested = Signal()      # Emitido ao clicar no botão Iniciar Simulação

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        # Controladores e referências de estado (injetados pela MainWindow)
        self.runner: SimulationRunner | None = None
        self.results_manager: ResultsManager | None = None
        self.state_provider: Callable[[], GUIState] | None = None
        self.latest_state: GUIState = GUIState()

        self._max_cores = multiprocessing.cpu_count()

        # Layout principal horizontal com divisor (Splitter)
        self.main_layout = QHBoxLayout(self)
        self.main_layout.setContentsMargins(12, 12, 12, 12)
        self.main_layout.setSpacing(16)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_layout.addWidget(splitter)

        # ── Coluna da Esquerda: Configuração da Execução ──────────────────
        self.config_container = QWidget()
        config_layout = QVBoxLayout(self.config_container)
        config_layout.setContentsMargins(0, 0, 0, 0)
        config_layout.setSpacing(12)

        # Grupo: Parâmetros de Execução
        self.run_group = QGroupBox("Parâmetros de Execução")
        run_layout = QVBoxLayout(self.run_group)
        run_layout.setContentsMargins(12, 24, 12, 12)
        run_layout.setSpacing(12)

        # 1. Modo de Execução (Combo)
        mode_row = QWidget()
        mode_row_layout = QHBoxLayout(mode_row)
        mode_row_layout.setContentsMargins(0, 0, 0, 0)
        
        mode_label = QLabel("Modo de Execução")
        mode_label.setMinimumWidth(140)
        mode_row_layout.addWidget(mode_label)

        self.run_mode_combo = QComboBox()
        self.run_mode_combo.addItems([
            "Simulação Única",
            "Varredura de Carga (Sweep Load)",
            "Varredura de Margem (Sweep Margin)",
            "Grade de Parâmetros (Grid Sweep)"
        ])
        self.run_mode_combo.currentTextChanged.connect(self._on_mode_changed)
        mode_row_layout.addWidget(self.run_mode_combo, 1)
        run_layout.addWidget(mode_row)

        # 2. Varredura de Cargas (Loads)
        self.loads_row = QWidget()
        loads_row_layout = QHBoxLayout(self.loads_row)
        loads_row_layout.setContentsMargins(0, 0, 0, 0)
        
        loads_label = QLabel("Varredura de Cargas")
        loads_label.setMinimumWidth(140)
        loads_row_layout.addWidget(loads_label)

        self.loads_input = QLineEdit()
        self.loads_input.setPlaceholderText("Ex: 50.0, 100.0, 150.0, 200.0, 250.0, 300.0")
        self.loads_input.textChanged.connect(self._validate_loads)
        loads_row_layout.addWidget(self.loads_input, 1)
        run_layout.addWidget(self.loads_row)

        # 3. Varredura de Margens (Margins)
        self.margins_row = QWidget()
        margins_row_layout = QHBoxLayout(self.margins_row)
        margins_row_layout.setContentsMargins(0, 0, 0, 0)
        
        margins_label = QLabel("Varredura de Margens")
        margins_label.setMinimumWidth(140)
        margins_row_layout.addWidget(margins_label)

        self.margins_input = QLineEdit()
        self.margins_input.setPlaceholderText("Ex: 0.0, 1.0, 2.0, 3.0")
        self.margins_input.textChanged.connect(self._validate_margins)
        margins_row_layout.addWidget(self.margins_input, 1)
        run_layout.addWidget(self.margins_row)

        # Warning de Validação
        self.validation_warning = QLabel("")
        self.validation_warning.setStyleSheet(f"color: {COLORS.error}; font-size: 10px; font-weight: bold;")
        self.validation_warning.setVisible(False)
        run_layout.addWidget(self.validation_warning)

        # 4. Episódios por Ponto de Simulação (Amostras)
        episodes_row = QWidget()
        episodes_row_layout = QHBoxLayout(episodes_row)
        episodes_row_layout.setContentsMargins(0, 0, 0, 0)

        episodes_label = QLabel("Episódios por Ponto")
        episodes_label.setMinimumWidth(140)
        episodes_label.setToolTip("Número de episódios a rodar por ponto de simulação (para tirar média e reduzir variância).")
        episodes_row_layout.addWidget(episodes_label)

        self.episodes_spin = QSpinBox()
        self.episodes_spin.setRange(1, 100)
        self.episodes_spin.setValue(1)
        self.episodes_spin.setToolTip("Geralmente de 1 a 10 para artigos científicos (aumenta o tempo de execução).")
        episodes_row_layout.addWidget(self.episodes_spin, 1)
        run_layout.addWidget(episodes_row)

        # 5. Paralelismo (Cores Slider)
        cores_row = QWidget()
        cores_row_layout = QVBoxLayout(cores_row)
        cores_row_layout.setContentsMargins(0, 0, 0, 0)
        cores_row_layout.setSpacing(6)

        cores_header = QHBoxLayout()
        cores_label = QLabel("Processos Paralelos (Cores)")
        cores_label.setMinimumWidth(140)
        cores_header.addWidget(cores_label)

        self.cores_val_label = QLabel("")
        self.cores_val_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.cores_val_label.setStyleSheet(f"color: {COLORS.accent}; font-weight: bold;")
        cores_header.addWidget(self.cores_val_label)
        cores_row_layout.addLayout(cores_header)

        self.cores_slider = QSlider(Qt.Orientation.Horizontal)
        self.cores_slider.setMinimum(1)
        self.cores_slider.setMaximum(self._max_cores)
        self.cores_slider.setValue(max(1, self._max_cores - 1))
        self.cores_slider.valueChanged.connect(self._on_cores_changed)
        cores_row_layout.addWidget(self.cores_slider)

        self.cores_warning = QLabel(
            "Aviso: Alocar todos os núcleos pode deixar a interface lenta durante a simulação."
        )
        self.cores_warning.setWordWrap(True)
        self.cores_warning.setStyleSheet(f"color: {COLORS.warning}; font-size: 9px;")
        self.cores_warning.setVisible(False)
        cores_row_layout.addWidget(self.cores_warning)
        run_layout.addWidget(cores_row)

        config_layout.addWidget(self.run_group)

        # Grupo: Painel de Controle de Execução (Botões e Progresso)
        self.control_group = QGroupBox("Status de Simulação")
        control_layout = QVBoxLayout(self.control_group)
        control_layout.setContentsMargins(12, 24, 12, 12)
        control_layout.setSpacing(12)

        # Widget de Progresso Integrado
        self.progress_widget = ProgressWidget()
        control_layout.addWidget(self.progress_widget)

        # Botões de controle de execução
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(10)

        self.start_btn = QPushButton("▶️ Iniciar Simulação")
        self.start_btn.setProperty("class", "success")
        self.start_btn.style().unpolish(self.start_btn)
        self.start_btn.style().polish(self.start_btn)
        self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_btn.clicked.connect(self._on_start_clicked)
        btn_layout.addWidget(self.start_btn, 1)

        self.cancel_btn = QPushButton("⏹️ Cancelar Simulação")
        self.cancel_btn.setProperty("class", "danger")
        self.cancel_btn.style().unpolish(self.cancel_btn)
        self.cancel_btn.style().polish(self.cancel_btn)
        self.cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._on_cancel_clicked)
        btn_layout.addWidget(self.cancel_btn)

        control_layout.addLayout(btn_layout)
        config_layout.addWidget(self.control_group)
        config_layout.addStretch()

        # ── Coluna da Direita: Terminal de Log de Eventos ─────────────────
        self.terminal_group = QGroupBox("Terminal de Eventos (Logs)")
        terminal_layout = QVBoxLayout(self.terminal_group)
        terminal_layout.setContentsMargins(12, 24, 12, 12)
        terminal_layout.setSpacing(8)

        self.log_terminal = QPlainTextEdit()
        self.log_terminal.setReadOnly(True)
        self.log_terminal.setPlaceholderText("Aguardando início da execução para exibir eventos...")
        self.log_terminal.setStyleSheet(f"""
            QPlainTextEdit {{
                background-color: {COLORS.input_bg};
                color: {COLORS.text};
                border: 1px solid {COLORS.border};
                border-radius: 6px;
                font-family: 'JetBrains Mono', 'Consolas', 'Courier New', monospace;
                font-size: 10px;
                line-height: 1.4;
            }}
        """)
        terminal_layout.addWidget(self.log_terminal)

        # Botão para limpar console
        self.clear_log_btn = QPushButton("Limpar Terminal")
        self.clear_log_btn.setProperty("class", "flat")
        self.clear_log_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_log_btn.setStyleSheet(f"font-size: 10px; padding: 4px 8px; min-height: 20px;")
        self.clear_log_btn.clicked.connect(self.log_terminal.clear)
        terminal_layout.addWidget(self.clear_log_btn, alignment=Qt.AlignmentFlag.AlignRight)

        # Adiciona ao Splitter
        splitter.addWidget(self.config_container)
        splitter.addWidget(self.terminal_group)
        splitter.setSizes([380, 420])

        # Inicializa rótulo de cores
        self._on_cores_changed(self.cores_slider.value())

    # ── Métodos de Controle de UI e Eventos ──────────────────────────────

    def setup_controllers(
        self,
        runner: SimulationRunner,
        results_manager: ResultsManager,
        state_provider: Callable[[], GUIState]
    ) -> None:
        """Injeta as dependências necessárias para a execução.

        Parameters
        ----------
        runner : SimulationRunner
            Controlador de simulação em paralelo.
        results_manager : ResultsManager
            Controlador de armazenamento e agregação de dados.
        state_provider : Callable[[], GUIState]
            Função callback para obter o estado mais recente de todos os painéis.
        """
        self.runner = runner
        self.results_manager = results_manager
        self.state_provider = state_provider

        # Conecta os sinais do SimulationRunner
        self.runner.sweep_started.connect(self._on_runner_started)
        self.runner.task_completed.connect(self._on_task_completed)
        self.runner.progress_updated.connect(self._on_progress_updated)
        self.runner.sweep_finished.connect(self._on_runner_finished)
        self.runner.sweep_cancelled.connect(self._on_runner_cancelled)
        self.runner.error_occurred.connect(self._on_runner_error)

    def _on_cores_changed(self, value: int) -> None:
        """Disparado quando o slider de CPU cores é movido."""
        self.cores_val_label.setText(f"{value} / {self._max_cores}")
        # Exibe aviso se todos os núcleos forem selecionados
        self.cores_warning.setVisible(value == self._max_cores)

    def _on_mode_changed(self, text: str) -> None:
        """Habilita/desabilita campos de input com base no modo selecionado."""
        if text == "Simulação Única":
            self.loads_row.setEnabled(False)
            self.margins_row.setEnabled(False)
        elif text == "Varredura de Carga (Sweep Load)":
            self.loads_row.setEnabled(True)
            self.margins_row.setEnabled(False)
        elif text == "Varredura de Margem (Sweep Margin)":
            self.margins_row.setEnabled(True)
            self.loads_row.setEnabled(False)
        elif text == "Grade de Parâmetros (Grid Sweep)":
            self.loads_row.setEnabled(True)
            self.margins_row.setEnabled(True)

    def _validate_loads(self, text: str) -> bool:
        """Valida o formato numérico da lista de cargas."""
        if not self.loads_row.isEnabled():
            self.loads_input.setStyleSheet("")
            self.validation_warning.setVisible(False)
            return True
        try:
            parse_float_list(text)
            self.loads_input.setStyleSheet("")
            self.validation_warning.setVisible(False)
            return True
        except ValueError:
            self.loads_input.setStyleSheet(f"border: 1px solid {COLORS.error};")
            self.validation_warning.setText("Valores de carga inválidos. Use números (floats) separados por vírgula ou espaço.")
            self.validation_warning.setVisible(True)
            return False

    def _validate_margins(self, text: str) -> bool:
        """Valida o formato numérico da lista de margens."""
        if not self.margins_row.isEnabled():
            self.margins_input.setStyleSheet("")
            self.validation_warning.setVisible(False)
            return True
        try:
            parse_float_list(text)
            self.margins_input.setStyleSheet("")
            self.validation_warning.setVisible(False)
            return True
        except ValueError:
            self.margins_input.setStyleSheet(f"border: 1px solid {COLORS.error};")
            self.validation_warning.setText("Valores de margem inválidos. Use números separados por vírgula ou espaço.")
            self.validation_warning.setVisible(True)
            return False

    def log(self, text: str, color: str = COLORS.text) -> None:
        """Imprime uma linha formatada com cor no terminal de log."""
        timestamp = time.strftime("[%H:%M:%S]")
        formatted_message = f"<span style='color: {COLORS.text_secondary};'>{timestamp}</span> <span style='color: {color};'>{text}</span>"
        self.log_terminal.appendHtml(formatted_message)
        self.log_terminal.ensureCursorVisible()

    # ── Ciclo de Execução ────────────────────────────────────────────────

    def _on_start_clicked(self) -> None:
        """Disparado quando o botão Iniciar é clicado."""
        # 1. Garante que os inputs de texto estejam válidos
        if not self._validate_loads(self.loads_input.text()) or not self._validate_margins(self.margins_input.text()):
            self.log("Falha ao iniciar: Parâmetros de varredura com sintaxe incorreta.", COLORS.error)
            return

        # 2. Notifica a janela principal para orquestrar a execução e salvamento no histórico
        self.start_requested.emit()

    def _on_cancel_clicked(self) -> None:
        """Solicita interrupção das simulações rodando em background."""
        if self.runner and self.runner.is_running():
            self.log("Solicitando cancelamento das tarefas em execução...", COLORS.warning)
            self.runner.cancel_sweep()

    def _create_run_config(self, state: GUIState) -> RunConfig:
        """Gera um objeto RunConfig estruturado a partir do GUIState."""
        # Mapeamento do combobox de modo
        mode_text = self.run_mode_combo.currentText()
        if mode_text == "Simulação Única":
            mode_enum = RunMode.SINGLE
        elif mode_text == "Varredura de Carga (Sweep Load)":
            mode_enum = RunMode.LOAD_SWEEP
        elif mode_text == "Varredura de Margem (Sweep Margin)":
            mode_enum = RunMode.MARGIN_SWEEP
        else:
            mode_enum = RunMode.GRID

        # Parsing de cargas
        sweep_loads = state.sweep_loads
        if self.loads_row.isEnabled():
            sweep_loads = parse_float_list(self.loads_input.text())

        # Parsing de margens
        sweep_margins = state.sweep_margins
        if self.margins_row.isEnabled():
            sweep_margins = parse_float_list(self.margins_input.text())

        return RunConfig(
            scenario_id=state.scenario_id,
            topology_id=state.topology_id,
            k_paths=state.k_paths,
            num_spectrum_resources=state.num_spectrum_resources,
            episode_length=state.episode_length,
            seed=state.seed if state.use_seed else None,
            max_span_length_km=state.max_span_length_km,
            default_attenuation_db_per_km=state.default_attenuation_db_per_km,
            default_noise_figure_db=state.default_noise_figure_db,
            channel_width=state.channel_width,
            frequency_slot_bandwidth=state.frequency_slot_bandwidth,
            launch_power_dbm=state.launch_power_dbm,
            traffic_mode=state.traffic_mode,
            bit_rates=tuple(state.bit_rates),
            bit_rate_probabilities=tuple(state.bit_rate_probabilities) if state.bit_rate_probabilities else None,
            load=state.load,
            mean_holding_time=state.mean_holding_time,
            qot_constraint=state.qot_constraint,
            margin=state.margin,
            modulations=state.modulations,
            modulations_to_consider=state.modulations_to_consider,
            measure_disruptions=state.measure_disruptions,
            drop_on_disruption=state.drop_on_disruption,
            mode=mode_enum,
            heuristic_ids=state.selected_heuristics,
            sweep_loads=sweep_loads,
            sweep_margins=sweep_margins,
            num_workers=int(self.cores_slider.value()),
            episodes=int(self.episodes_spin.value())
        )

    # ── Interface Pública para Controle Externo (MainWindow) ────────────

    def on_simulation_started(self, total_tasks: int) -> None:
        """Notifica o painel que o lote de simulações iniciou."""
        self._on_runner_started(total_tasks)

    def on_simulation_finished(self) -> None:
        """Notifica o painel que o lote de simulações foi finalizado."""
        self._reset_ui_after_run()

    def log_message(self, message: str, color: str = COLORS.text) -> None:
        """Adiciona uma mensagem formatada ao terminal de log."""
        self.log(message, color)

    # ── Callbacks de Sinais do SimulationRunner ─────────────────────────

    def _on_runner_started(self, total_tasks: int) -> None:
        """Chamado no início de um lote de simulações."""
        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.run_group.setEnabled(False)
        self.progress_widget.reset()
        self.progress_widget.update_progress(0, total_tasks, "Iniciando processos...")
        self.log(f"Lote de simulação iniciado. Total de tarefas a computar: {total_tasks}", COLORS.info)
        self.log(f"Utilizando pool de {self.cores_slider.value()} subprocessos em modo 'spawn'.", COLORS.info)

    def _on_task_completed(self, result: dict) -> None:
        """Chamado a cada tarefa concluída com sucesso ou erro."""
        heuristic = result.get("heuristic_id", "unknown")
        load = result.get("load", 0.0)
        margin = result.get("margin", 0.0)
        
        if result.get("status") == "success":
            blocking = result.get("service_blocking_rate", 0.0) * 100.0
            time_spent = result.get("episode_time_s", 0.0)
            self.log(
                f"OK -> Heurística: '{heuristic}' | Carga: {load:.1f} Erlangs | Margem: {margin:.1f} dB | Bloqueio: {blocking:.2f}% | Tempo: {time_spent:.2f}s",
                COLORS.success
            )
        else:
            err = result.get("error", "Erro desconhecido")
            self.log(f"FALHA -> Heurística: '{heuristic}' | Carga: {load:.1f} | Margem: {margin:.1f} | Erro: {err}", COLORS.error)

    def _on_progress_updated(self, completed: int, total: int, eta_seconds: float) -> None:
        """Atualiza a barra de progresso visual."""
        status_text = f"Processando: {completed} de {total} tarefas concluídas"
        self.progress_widget.update_progress(completed, total, status_text)

    def _on_runner_finished(self, results: list) -> None:
        """Chamado na conclusão bem-sucedida de todas as tarefas."""
        self.log(f"Execução de simulações finalizada! {len(results)} tarefas concluídas.", COLORS.success)
        self._reset_ui_after_run()

        # Alimenta o gerenciador de resultados global
        if self.results_manager:
            self.results_manager.set_results(results)

        # Emite sinal indicando que há novos resultados
        self.simulation_finished.emit()

    def _on_runner_cancelled(self) -> None:
        """Chamado quando a execução é cancelada pelo usuário."""
        self.log("Execução interrompida pelo usuário.", COLORS.warning)
        self._reset_ui_after_run()

    def _on_runner_error(self, err_msg: str) -> None:
        """Chamado sob qualquer falha sistêmica ou travamento."""
        self.log(f"Erro do Executor: {err_msg}", COLORS.error)
        self._reset_ui_after_run()

    def _reset_ui_after_run(self) -> None:
        """Restaura a disponibilidade dos controles do formulário."""
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.run_group.setEnabled(True)

    # ── Persistência de Estado do Painel (GUIState) ─────────────────────

    def load_state(self, state: GUIState) -> None:
        """Preenche o painel com as opções obtidas do estado global.

        Parameters
        ----------
        state : GUIState
            Estado da GUI.
        """
        self.latest_state = state

        # Modo de Execução
        mode_str = state.run_mode.lower()
        if mode_str == "single":
            self.run_mode_combo.setCurrentText("Simulação Única")
        elif mode_str == "load_sweep":
            self.run_mode_combo.setCurrentText("Varredura de Carga (Sweep Load)")
        elif mode_str == "margin_sweep":
            self.run_mode_combo.setCurrentText("Varredura de Margem (Sweep Margin)")
        elif mode_str == "grid":
            self.run_mode_combo.setCurrentText("Grade de Parâmetros (Grid Sweep)")

        # Inputs textuais
        self.loads_input.setText(", ".join(map(str, state.sweep_loads)))
        self.margins_input.setText(", ".join(map(str, state.sweep_margins)))

        # Episódios por ponto
        self.episodes_spin.setValue(state.episodes)

        # Cores Slider
        workers = state.num_workers if state.num_workers is not None else max(1, self._max_cores - 1)
        self.cores_slider.setValue(workers)

        # Força atualização do layout habilitado/desabilitado
        self._on_mode_changed(self.run_mode_combo.currentText())

    def update_state(self, state: GUIState) -> None:
        """Exporta as preferências de execução de volta para a estrutura de estado global.

        Parameters
        ----------
        state : GUIState
            Estado da GUI a ser atualizado.
        """
        # Modo de Execução
        combo_text = self.run_mode_combo.currentText()
        if combo_text == "Simulação Única":
            state.run_mode = "single"
        elif combo_text == "Varredura de Carga (Sweep Load)":
            state.run_mode = "load_sweep"
        elif combo_text == "Varredura de Margem (Sweep Margin)":
            state.run_mode = "margin_sweep"
        elif combo_text == "Grade de Parâmetros (Grid Sweep)":
            state.run_mode = "grid"

        # Varredura de Cargas
        if self.loads_row.isEnabled():
            try:
                state.sweep_loads = parse_float_list(self.loads_input.text())
            except ValueError:
                pass  # Mantém valor anterior se inválido

        # Varredura de Margens
        if self.margins_row.isEnabled():
            try:
                state.sweep_margins = parse_float_list(self.margins_input.text())
            except ValueError:
                pass  # Mantém valor anterior se inválido

        # Episódios
        state.episodes = int(self.episodes_spin.value())

        # Cores
        state.num_workers = int(self.cores_slider.value())
