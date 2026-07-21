"""
Janela principal (MainWindow) da GUI do Optical Networking Gym.

Orquestra todos os painéis da interface, sincroniza o estado global da GUI,
gerencia o salvamento/carregamento de configurações e conecta os controladores
de simulação aos componentes de visualização.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QListWidget,
    QStackedWidget,
    QMessageBox,
    QFileDialog,
    QLabel,
    QFrame,
)
from PySide6.QtCore import Qt, Slot
from PySide6.QtGui import QAction, QIcon

from .theme import COLORS, ICON_SIZE, SIDEBAR_WIDTH, apply_theme
from .models.gui_config import GUIState
from .models.run_config import RunConfig, HEURISTIC_CATALOG
from .controllers.simulation_runner import SimulationRunner
from .controllers.results_manager import ResultsManager
from .controllers.history_manager import HistoryManager
from .panels.scenario_panel import ScenarioPanel
from .panels.physics_panel import PhysicsPanel
from .panels.traffic_panel import TrafficPanel
from .panels.qot_panel import QoTPanel
from .panels.heuristics_panel import HeuristicsPanel
from .panels.execution_panel import ExecutionPanel
from .panels.results_panel import ResultsPanel
from .panels.history_panel import HistoryPanel

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Janela principal da aplicação desktop."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Optical Networking Gym — Simulador de Redes Ópticas v2")
        self.resize(1200, 750)
        self.setMinimumSize(1000, 650)

        # ── Estado e Controladores ────────────────────────────────
        self.state = GUIState()
        self.runner = SimulationRunner()
        self.results_manager = ResultsManager()
        self.history_manager = HistoryManager()
        self._last_run_config: RunConfig | None = None

        # Caminho padrão para salvar configurações
        self._config_dir = Path.home() / ".optical_networking_gym"
        self._config_dir.mkdir(exist_ok=True)
        self._default_config_path = self._config_dir / "gui_default_settings.json"

        # Tentar carregar configurações padrão anteriores
        if self._default_config_path.exists():
            try:
                self.state = GUIState.load_from_file(self._default_config_path)
            except Exception as e:
                logger.warning(f"Erro ao carregar configurações padrão: {e}")

        # Aplicar tema salvo no estado
        from PySide6.QtWidgets import QApplication
        app_inst = QApplication.instance()
        if app_inst:
            apply_theme(app_inst, theme=self.state.theme)

        # ── Componentes de Interface ─────────────────────────────
        self._setup_ui()
        self._setup_menu_bar()
        self._setup_status_bar()

        # Conectar sinais
        self._connect_signals()

        # Carregar configurações do estado para os painéis
        self.write_settings_to_ui()

        # Selecionar o primeiro painel na barra lateral
        self.sidebar.setCurrentRow(self.state.last_active_tab)

    def _setup_ui(self) -> None:
        """Cria e organiza os painéis da interface."""
        central_widget = QWidget(self)
        self.setCentralWidget(central_widget)

        # Layout horizontal principal
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # ── Barra Lateral de Navegação (Sidebar) ──────────────────
        sidebar_widget = QWidget(self)
        sidebar_widget.setFixedWidth(SIDEBAR_WIDTH)
        sidebar_widget.setObjectName("Sidebar")
        sidebar_widget.setStyleSheet(
            f"background-color: {COLORS.surface};"
            f"border-right: 1px solid {COLORS.border};"
        )

        sidebar_layout = QVBoxLayout(sidebar_widget)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.setSpacing(0)

        # Cabeçalho da Barra Lateral
        header_frame = QFrame(sidebar_widget)
        header_frame.setFrameShape(QFrame.Shape.NoFrame)
        header_frame.setStyleSheet(
            f"background-color: {COLORS.primary};"
            f"border-bottom: 1px solid {COLORS.border};"
            "padding: 16px;"
        )
        header_layout = QVBoxLayout(header_frame)
        header_layout.setContentsMargins(8, 8, 8, 8)
        header_layout.setSpacing(4)

        title_label = QLabel("Optical Gym v2", header_frame)
        title_label.setProperty("class", "heading")
        title_label.setStyleSheet("font-size: 16px; font-weight: 700; color: #ffffff;")
        
        subtitle_label = QLabel("Painel do Simulador", header_frame)
        subtitle_label.setProperty("class", "caption")
        subtitle_label.setStyleSheet("color: #e2e8f0;")

        header_layout.addWidget(title_label)
        header_layout.addWidget(subtitle_label)
        sidebar_layout.addWidget(header_frame)

        # Lista de abas da barra lateral
        self.sidebar = QListWidget(sidebar_widget)
        self.sidebar.setObjectName("SidebarList")
        self.sidebar.addItems([
            "📋 Cenário de Rede",
            "⚡ Física da Fibra",
            "📡 Tráfego & Demandas",
            "📶 QoT & Modulações",
            "🧮 Heurísticas RMSA",
            "▶️ Executar Simulação",
            "📊 Análise & Gráficos",
            "📜 Histórico"
        ])
        sidebar_layout.addWidget(self.sidebar)
        main_layout.addWidget(sidebar_widget)

        # ── Área de Conteúdo (StackedWidget) ──────────────────────
        self.container = QStackedWidget(central_widget)
        self.container.setStyleSheet(f"background-color: {COLORS.background}; padding: 12px;")

        # Instanciar painéis
        self.scenario_panel = ScenarioPanel(self)
        self.physics_panel = PhysicsPanel(self)
        self.traffic_panel = TrafficPanel(self)
        self.qot_panel = QoTPanel(self)
        self.heuristics_panel = HeuristicsPanel(self)
        self.execution_panel = ExecutionPanel(self)
        self.results_panel = ResultsPanel(self)
        self.history_panel = HistoryPanel(self)

        # Injetar controladores nos painéis
        self.execution_panel.setup_controllers(
            runner=self.runner,
            results_manager=self.results_manager,
            state_provider=self.read_settings_from_ui
        )
        self.results_panel.setup_controllers(
            results_manager=self.results_manager
        )
        self.history_panel.setup_controllers(
            history_manager=self.history_manager
        )

        # Adicionar painéis ao container
        self.container.addWidget(self.scenario_panel)
        self.container.addWidget(self.physics_panel)
        self.container.addWidget(self.traffic_panel)
        self.container.addWidget(self.qot_panel)
        self.container.addWidget(self.heuristics_panel)
        self.container.addWidget(self.execution_panel)
        self.container.addWidget(self.results_panel)
        self.container.addWidget(self.history_panel)

        main_layout.addWidget(self.container)

    def _setup_menu_bar(self) -> None:
        """Configura a barra de menu superior."""
        menu_bar = self.menuBar()

        # ── Menu Arquivo ──────────────────────────────────────────
        file_menu = menu_bar.addMenu("&Arquivo")

        load_action = QAction("&Carregar Configuração...", self)
        load_action.triggered.connect(self.action_load_settings)
        file_menu.addAction(load_action)

        save_action = QAction("&Salvar Configuração...", self)
        save_action.triggered.connect(self.action_save_settings)
        file_menu.addAction(save_action)

        file_menu.addSeparator()

        exit_action = QAction("S&air", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # ── Menu Simulação ────────────────────────────────────────
        sim_menu = menu_bar.addMenu("&Simulação")

        run_action = QAction("&Iniciar Simulação", self)
        run_action.triggered.connect(self.action_run_simulations)
        sim_menu.addAction(run_action)

        cancel_action = QAction("&Cancelar Simulação", self)
        cancel_action.triggered.connect(self.runner.cancel)
        sim_menu.addAction(cancel_action)

        # ── Menu Visualização ──────────────────────────────────────
        view_menu = menu_bar.addMenu("&Visualização")

        light_theme_action = QAction("☀️ Tema Claro", self)
        light_theme_action.triggered.connect(lambda: self.action_set_theme("light"))
        view_menu.addAction(light_theme_action)

        dark_theme_action = QAction("🌙 Tema Escuro", self)
        dark_theme_action.triggered.connect(lambda: self.action_set_theme("dark"))
        view_menu.addAction(dark_theme_action)

        # ── Menu Ajuda ────────────────────────────────────────────
        help_menu = menu_bar.addMenu("A&juda")

        about_action = QAction("&Sobre o Simulador...", self)
        about_action.triggered.connect(self.action_about)
        help_menu.addAction(about_action)

    def _setup_status_bar(self) -> None:
        """Configura a barra de status inferior."""
        status = self.statusBar()
        self.status_label = QLabel("Pronto", self)
        status.addWidget(self.status_label)

        self.cpu_label = QLabel("", self)
        status.addPermanentWidget(self.cpu_label)

    def _connect_signals(self) -> None:
        """Conecta os sinais de eventos entre a barra lateral e os painéis."""
        # Barra lateral muda a visualização do container stacked
        self.sidebar.currentRowChanged.connect(self.container.setCurrentIndex)
        self.sidebar.currentRowChanged.connect(self._tab_changed)

        # Conectar sinal do botão Iniciar no painel de execução à ação principal de simulação
        self.execution_panel.start_requested.connect(self.action_run_simulations)

        # Conectar sinais do SimulationRunner
        self.runner.task_completed.connect(self._on_task_completed)
        self.runner.all_completed.connect(self._on_all_tasks_completed)
        self.runner.error_occurred.connect(self._on_runner_error)
        self.runner.progress_updated.connect(self._on_progress_updated)

    def _tab_changed(self, index: int) -> None:
        """Salva a última aba ativa e sincroniza estados se necessário."""
        self.state.last_active_tab = index
        
        # Se entrar na aba de execução ou de resultados, lê dados dos painéis primeiro
        if index in (5, 6):
            self.read_settings_from_ui()

    # ── Sincronização UI <=> GUIState ────────────────────────────

    def read_settings_from_ui(self) -> GUIState:
        """Coleta as configurações de todos os painéis e atualiza o estado.

        Returns
        -------
        GUIState
            Estado de configuração atualizado da GUI.
        """
        # 1. Painel de Cenário
        self.scenario_panel.update_state(self.state)

        # 2. Painel Físico
        self.physics_panel.update_state(self.state)

        # 3. Painel de Tráfego
        self.traffic_panel.update_state(self.state)

        # 4. Painel QoT
        self.qot_panel.update_state(self.state)

        # 5. Painel de Heurísticas
        self.heuristics_panel.update_state(self.state)

        # 6. Painel de Execução
        self.execution_panel.update_state(self.state)

        return self.state

    def write_settings_to_ui(self) -> None:
        """Atualiza todos os painéis da GUI com base no estado atual."""
        # 1. Cenário
        self.scenario_panel.load_state(self.state)

        # 2. Física
        self.physics_panel.load_state(self.state)

        # 3. Tráfego
        self.traffic_panel.load_state(self.state)

        # 4. QoT
        self.qot_panel.load_state(self.state)

        # 5. Heurísticas
        self.heuristics_panel.load_state(self.state)

        # 6. Execução
        self.execution_panel.load_state(self.state)

    def get_run_config(self) -> RunConfig:
        """Gera um RunConfig adequado a partir do estado atual da GUI.

        Returns
        -------
        RunConfig
            Configuração de execução para o simulador.
        """
        # Força leitura atualizada
        self.read_settings_from_ui()

        # Determinar seed nula se usar semente estiver desmarcado
        seed_value = self.state.seed if self.state.use_seed else None

        # Converter do estado string do modo de execução para a enumeração correspondente
        from .models.run_config import RunMode
        run_mode = RunMode(self.state.run_mode)

        return RunConfig(
            scenario_id=self.state.scenario_id,
            topology_id=self.state.topology_id,
            k_paths=self.state.k_paths,
            num_spectrum_resources=self.state.num_spectrum_resources,
            episode_length=self.state.episode_length,
            seed=seed_value,
            max_span_length_km=self.state.max_span_length_km,
            default_attenuation_db_per_km=self.state.default_attenuation_db_per_km,
            default_noise_figure_db=self.state.default_noise_figure_db,
            channel_width=self.state.channel_width,
            frequency_slot_bandwidth=self.state.frequency_slot_bandwidth,
            launch_power_dbm=self.state.launch_power_dbm,
            traffic_mode=self.state.traffic_mode,
            bit_rates=tuple(self.state.bit_rates),
            bit_rate_probabilities=tuple(self.state.bit_rate_probabilities) if self.state.bit_rate_probabilities else None,
            load=self.state.load,
            mean_holding_time=self.state.mean_holding_time,
            qot_constraint=self.state.qot_constraint,
            margin=self.state.margin,
            modulations=self.state.modulations,
            modulations_to_consider=self.state.modulations_to_consider,
            measure_disruptions=self.state.measure_disruptions,
            drop_on_disruption=self.state.drop_on_disruption,
            mode=run_mode,
            heuristic_ids=self.state.selected_heuristics,
            sweep_loads=self.state.sweep_loads,
            sweep_margins=self.state.sweep_margins,
            num_workers=self.state.num_workers,
        )

    # ── Ações e Eventos ──────────────────────────────────────────

    @Slot()
    def action_run_simulations(self) -> None:
        """Coleta as configurações e inicia a execução paralela de simulações."""
        try:
            run_config = self.get_run_config()

            if not run_config.heuristic_ids:
                QMessageBox.warning(
                    self,
                    "Sem Heurísticas",
                    "Por favor, selecione pelo menos uma heurística para executar a simulação.",
                )
                self.sidebar.setCurrentRow(4)  # Mudar para aba Heurísticas
                return

            self._last_run_config = run_config

            # Atualizar status bar e painel de execução
            self.status_label.setText("Rodando simulações...")
            self.execution_panel.on_simulation_started(run_config.total_tasks)

            # Garantir que a aba ativa seja a de Execução
            self.sidebar.setCurrentRow(5)

            # Limpar resultados anteriores no manager
            self.results_manager.clear()

            # Disparar simulação assíncrona
            self.runner.start(run_config)

        except Exception as e:
            QMessageBox.critical(
                self,
                "Erro de Configuração",
                f"Erro ao inicializar as configurações da simulação:\n{str(e)}",
            )
            logger.exception("Erro ao rodar simulações")

    @Slot(dict)
    def _on_task_completed(self, result: dict[str, Any]) -> None:
        """Acionado a cada tarefa individual concluída."""
        self.results_manager.add_result(result)
        
        # Converter ID da heurística para nome legível
        h_name = result["heuristic_id"]
        for entry in HEURISTIC_CATALOG:
            if entry.id == result["heuristic_id"]:
                h_name = entry.name
                break

        # Logar na janela de logs
        self.execution_panel.log_message(
            f"Tarefa Concluída: Carga={result['load']:.1f} Erlangs, "
            f"Margem={result['margin']:.1f} dB, Heurística={h_name}\n"
            f" -> Bloqueio de conexões: {result['service_blocking_rate']*100:.2f}%\n"
            f" -> Bloqueio de bits: {result['bit_rate_blocking_rate']*100:.2f}%\n"
            f" -> Conexões interrompidas: {result['disrupted_services']} "
            f"({result['disrupted_services_rate']*100:.2f}%)\n"
            f" -> Tempo decorrido: {result['elapsed_s']:.2f}s\n"
            f"--------------------------------------------------"
        )

    @Slot(list)
    def _on_all_tasks_completed(self, results: list[dict[str, Any]]) -> None:
        """Acionado quando todo o lote de simulações finaliza."""
        self.status_label.setText("Simulação concluída com sucesso.")
        self.execution_panel.on_simulation_finished()

        # Enviar resultados para o painel de resultados
        self.results_panel.update_results()

        # Registrar no histórico automaticamente
        if self._last_run_config:
            config_dict = self.state.to_dict()
            self.history_manager.add_record(
                config=config_dict,
                results=results,
            )
            self.history_panel.refresh_list()

        # Mudar automaticamente para a aba de resultados
        self.sidebar.setCurrentRow(6)

        QMessageBox.information(
            self,
            "Execução Concluída",
            f"Todas as {len(results)} simulações foram executadas com sucesso!\n"
            "Os gráficos e dados já estão disponíveis na aba 'Análise & Gráficos'.",
        )

    def action_set_theme(self, theme_name: str) -> None:
        """Altera o tema visual da aplicação (light ou dark)."""
        from PySide6.QtWidgets import QApplication
        app_inst = QApplication.instance()
        if app_inst:
            apply_theme(app_inst, theme=theme_name)
            self.state.theme = theme_name

            # Força re-aplicação completa do estilo QSS em todos os widgets ativos
            self.style().unpolish(self)
            self.style().polish(self)
            for widget in self.findChildren(QWidget):
                widget.style().unpolish(widget)
                widget.style().polish(widget)
                widget.update()

            # Atualiza gráficos no canvas do matplotlib
            try:
                self.results_panel.update_plot()
            except Exception:
                pass
            self.statusBar().showMessage(f"Tema alterado para '{theme_name}'", 3000)

    @Slot(str)
    def _on_runner_error(self, err_msg: str) -> None:
        """Tratamento de erro geral vindo do runner."""
        self.status_label.setText("Erro na execução.")
        self.execution_panel.on_simulation_finished()
        self.execution_panel.log_message(f"[ERRO CRÍTICO] {err_msg}", success=False)
        
        QMessageBox.critical(
            self,
            "Erro de Simulação",
            f"Ocorreu um erro durante a execução do processo:\n{err_msg}",
        )

    @Slot(int, int, float)
    def _on_progress_updated(self, done: int, total: int, eta: float) -> None:
        """Acionado a cada progresso para atualizar a barra e labels."""
        self.execution_panel.update_progress(done, total, eta)
        self.status_label.setText(f"Progresso: {done}/{total} simulações concluídas")

    # ── Salvar e Carregar Configurações ────────────────────────────

    @Slot()
    def action_save_settings(self) -> None:
        """Salva a configuração atual da GUI em arquivo JSON."""
        self.read_settings_from_ui()
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Salvar Configurações",
            str(self._config_dir),
            "Configuração do Simulador (*.json)",
        )
        if file_path:
            try:
                p = Path(file_path)
                self.state.save_to_file(p)
                # Salvar também como padrão da próxima sessão
                self.state.save_to_file(self._default_config_path)
                self.statusBar().showMessage(f"Configurações salvas em {p.name}", 3000)
            except Exception as e:
                QMessageBox.critical(
                    self,
                    "Erro ao Salvar",
                    f"Não foi possível salvar o arquivo:\n{str(e)}",
                )

    @Slot()
    def action_load_settings(self) -> None:
        """Carrega a configuração da GUI a partir de arquivo JSON."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Carregar Configurações",
            str(self._config_dir),
            "Configuração do Simulador (*.json)",
        )
        if file_path:
            try:
                p = Path(file_path)
                self.state = GUIState.load_from_file(p)
                self.write_settings_to_ui()
                self.sidebar.setCurrentRow(self.state.last_active_tab)
                self.statusBar().showMessage(f"Configurações carregadas de {p.name}", 3000)
            except Exception as e:
                QMessageBox.critical(
                    self,
                    "Erro ao Carregar",
                    f"Não foi possível ler o arquivo de configuração:\n{str(e)}",
                )

    @Slot()
    def action_about(self) -> None:
        """Mostra janela explicativa sobre o projeto e simulador."""
        QMessageBox.about(
            self,
            "Sobre o Optical Networking Gym",
            "<h3>Optical Networking Gym GUI</h3>"
            "<p>Interface gráfica profissional e acadêmica desenvolvida para o simulador "
            "de redes ópticas baseado em ginásio (Gymnasium).</p>"
            "<p><b>Recursos:</b></p>"
            "<ul>"
            "  <li>Configuração física, lógica e de tráfego sem linha de comando.</li>"
            "  <li>Execução paralela (multiprocessing) para sweeps rápidos.</li>"
            "  <li>Algoritmos clássicos e heurísticas avançadas RMSA.</li>"
            "  <li>Geração de gráficos com qualidade científica prontos para artigos.</li>"
            "</ul>"
            "<p>Desenvolvido para apoio de pesquisa e suporte de aulas na UFPA.</p>"
            "<p>Versão 2.0.0 (PySide6 / Cython backend)</p>"
        )

    def closeEvent(self, event: Any) -> None:
        """Garante cancelamento das simulações antes de fechar."""
        if self.runner.is_running():
            reply = QMessageBox.question(
                self,
                "Simulação Ativa",
                "Uma simulação está em andamento. Deseja cancelar e sair mesmo assim?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.runner.cancel()
                # Salvar sessão atual antes de sair
                self.read_settings_from_ui()
                try:
                    self.state.save_to_file(self._default_config_path)
                except Exception:
                    pass
                event.accept()
            else:
                event.ignore()
                return

        # Salvar sessão atual antes de sair
        self.read_settings_from_ui()
        try:
            self.state.save_to_file(self._default_config_path)
        except Exception:
            pass
        event.accept()
