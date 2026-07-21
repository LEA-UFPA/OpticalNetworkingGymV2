"""Painel de Resultados e Análise de Desempenho.

Exibe as métricas consolidadas das simulações em tabelas interativas e gráficos
de desempenho Matplotlib. Permite exportar dados em formato CSV, gráficos em
alta resolução PNG e vetores PDF/SVG, fornecendo interpretações teóricas e
educacionais em português para cada tipo de gráfico.

Organizado em 3 sub-abas:
  1. Gráficos — plots Matplotlib interativos
  2. Resultados Brutos — tabela detalhada com explicações de cada métrica
  3. Espectro — visualização de slots espectrais do último resultado
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QPushButton,
    QTableWidget, QTableWidgetItem, QHeaderView, QTextBrowser, QFrame,
    QSplitter, QFileDialog, QMessageBox, QGroupBox, QTabWidget,
    QScrollArea, QSizePolicy,
)

from optical_networking_gym_v2.gui.theme import COLORS, FONT_FAMILY
from optical_networking_gym_v2.gui.models.gui_config import GUIState
from optical_networking_gym_v2.gui.controllers.results_manager import ResultsManager
from optical_networking_gym_v2.gui.widgets.plot_canvas import PlotCanvas


# ── Dicionário de explicações para cada métrica ──────────────────────────
METRIC_EXPLANATIONS = {
    "services_processed": (
        "Serviços Processados",
        "Total de requisições de conexão óptica geradas e processadas pelo simulador "
        "durante o episódio. Corresponde ao episode_length configurado.",
    ),
    "services_accepted": (
        "Serviços Aceitos",
        "Requisições que foram alocadas com sucesso na rede, ou seja, encontraram "
        "caminho, modulação e slots espectrais disponíveis que atendem a restrição de QoT.",
    ),
    "services_blocked_resources": (
        "Bloqueados por Recursos",
        "Requisições rejeitadas porque não havia slots espectrais contíguos "
        "livres em nenhum dos k-caminhos candidatos. Indica saturação do espectro.",
    ),
    "services_blocked_qot": (
        "Bloqueados por QoT",
        "Requisições rejeitadas porque a OSNR estimada ficou abaixo do limiar "
        "mínimo exigido pela modulação, mesmo havendo slots livres. Ocorre em "
        "rotas longas ou com muita interferência NLI.",
    ),
    "services_rejected_by_agent": (
        "Rejeitados pelo Agente",
        "Requisições rejeitadas pela decisão do agente/heurística (ação de bloqueio "
        "explícito). Em heurísticas clássicas, geralmente é zero.",
    ),
    "bit_rate_requested": (
        "Bit Rate Solicitado (Gbps)",
        "Soma total das taxas de bit de todas as requisições geradas no episódio. "
        "Reflete a demanda de tráfego total da rede.",
    ),
    "bit_rate_provisioned": (
        "Bit Rate Provisionado (Gbps)",
        "Soma das taxas de bit das requisições aceitas. A diferença entre "
        "solicitado e provisionado indica a capacidade perdida por bloqueio.",
    ),
    "disrupted_services": (
        "Serviços Interrompidos",
        "Conexões ativas que sofreram degradação de OSNR abaixo do limiar "
        "devido à ativação de canais adjacentes (interferência NLI). "
        "Relevante apenas quando measure_disruptions está habilitado.",
    ),
    "services_dropped_qot": (
        "Serviços Derrubados (QoT)",
        "Conexões ativas que foram desconectadas porque a OSNR caiu abaixo "
        "do limiar após disrupção, quando drop_on_disruption está habilitado.",
    ),
    "service_blocking_rate": (
        "Taxa de Bloqueio de Serviço",
        "Fração de requisições bloqueadas sobre o total processado. "
        "É a principal métrica de desempenho em redes RMSA. "
        "Valores típicos: 0.01% (rede folgada) a 10%+ (rede saturada).",
    ),
    "service_served_rate": (
        "Taxa de Serviço",
        "Fração de requisições aceitas sobre o total processado. "
        "Complementar à taxa de bloqueio: served_rate = 1 - blocking_rate.",
    ),
    "bit_rate_blocking_rate": (
        "Taxa de Bloqueio de Bits",
        "Fração da capacidade em Gbps bloqueada. Difere da taxa de bloqueio "
        "por serviço pois pondera pelo tamanho da conexão: bloquear uma "
        "conexão de 400G é mais prejudicial que bloquear uma de 10G.",
    ),
    "disrupted_services_rate": (
        "Taxa de Disrupções",
        "Fração de serviços que sofreram interrupção sobre o total aceito. "
        "Indica a instabilidade da rede óptica sob carregamento dinâmico.",
    ),
    "episode_time_s": (
        "Tempo de Execução (s)",
        "Tempo de parede (wall-clock) gasto para executar o episódio completo "
        "no subprocesso. Inclui geração de tráfego, alocação e cálculo de QoT.",
    ),
}


class ResultsPanel(QWidget):
    """Painel da interface responsável pela visualização e exportação de resultados.

    Integra o PlotCanvas do Matplotlib com o ResultsManager e gerencia as visões de
    tabela e explicações pedagógicas dinâmicas dos resultados.

    Organizado em 3 sub-abas: Gráficos, Resultados Brutos e Espectro.
    """

    state_changed = Signal()  # Sinal para notificar mudanças de estado, se necessário

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self.results_manager: ResultsManager | None = None
        self._last_slot_allocation = None  # Cache do último snapshot de slots

        # Layout principal
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(0)

        # ── Sub-abas (TabWidget) ──────────────────────────────
        self.tab_widget = QTabWidget()
        main_layout.addWidget(self.tab_widget)

        # Tab 1: Gráficos
        self._build_charts_tab()

        # Tab 2: Resultados Brutos
        self._build_raw_results_tab()

        # Tab 3: Espectro
        self._build_spectrum_tab()

    # ── Construção das Abas ──────────────────────────────────────────

    def _build_charts_tab(self) -> None:
        """Constrói a aba de gráficos Matplotlib."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(12)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # ── Coluna Esquerda: Gráfico ──
        chart_container = QWidget()
        chart_layout = QVBoxLayout(chart_container)
        chart_layout.setContentsMargins(0, 0, 0, 0)
        chart_layout.setSpacing(12)

        # Controle de seleção de gráfico
        self.chart_control_frame = QFrame()
        self.chart_control_frame.setObjectName("ChartControlFrame")
        self.chart_control_frame.setStyleSheet(f"""
            QFrame#ChartControlFrame {{
                background-color: {COLORS.surface};
                border: 1px solid {COLORS.border};
                border-radius: 8px;
            }}
        """)
        control_inner_layout = QHBoxLayout(self.chart_control_frame)
        control_inner_layout.setContentsMargins(12, 10, 12, 10)

        chart_label = QLabel("Visualizar Gráfico:")
        chart_label.setStyleSheet(f"font-family: {FONT_FAMILY}; font-weight: bold; font-size: 11px;")
        control_inner_layout.addWidget(chart_label)

        self.chart_combo = QComboBox()
        self.chart_combo.addItems([
            "Taxa de Bloqueio vs. Carga",
            "Bloqueio de Taxa de Bits vs. Carga",
            "Interrupções de Serviços vs. Carga",
            "Histograma de Modulações",
            "Comparação de Heurísticas (Tempo Médio)",
            "Comparação de Heurísticas (Bloqueio Médio)"
        ])
        self.chart_combo.currentTextChanged.connect(self._on_chart_type_changed)
        control_inner_layout.addWidget(self.chart_combo, 1)

        chart_layout.addWidget(self.chart_control_frame)

        # Canvas Matplotlib
        self.plot_canvas = PlotCanvas(self)
        chart_layout.addWidget(self.plot_canvas, 1)

        # Texto educacional dinâmico
        self.edu_group = QGroupBox("Interpretação e Aprendizado Acadêmico")
        self.edu_group.setStyleSheet("QGroupBox { margin-top: 4px; padding-top: 20px; }")
        edu_layout = QVBoxLayout(self.edu_group)
        edu_layout.setContentsMargins(12, 12, 12, 12)

        self.edu_view = QTextBrowser()
        self.edu_view.setFrameShape(QFrame.Shape.NoFrame)
        self.edu_view.setStyleSheet(f"""
            QTextBrowser {{
                background-color: {COLORS.input_bg};
                color: {COLORS.text};
                border: 1px solid {COLORS.border};
                border-radius: 6px;
                font-family: {FONT_FAMILY};
                font-size: 11px;
                padding: 10px;
                line-height: 1.4;
            }}
        """)
        edu_layout.addWidget(self.edu_view)
        chart_layout.addWidget(self.edu_group)
        self.edu_group.setMaximumHeight(150)

        # ── Coluna Direita: Tabela resumida e exportações ──
        table_container = QWidget()
        table_layout = QVBoxLayout(table_container)
        table_layout.setContentsMargins(0, 0, 0, 0)
        table_layout.setSpacing(12)

        # Tabela de Métricas (resumida)
        self.table_group = QGroupBox("Métricas Consolidadas de Desempenho")
        self.table_group.setStyleSheet("QGroupBox { margin-top: 0px; }")
        table_group_layout = QVBoxLayout(self.table_group)
        table_group_layout.setContentsMargins(12, 24, 12, 12)

        self.table = QTableWidget()
        self.table.setColumnCount(7)
        self.table.setHorizontalHeaderLabels([
            "Carga (Erlang)",
            "Margem (dB)",
            "Heurística",
            "Bloqueio (Serv)",
            "Bloqueio (Bits)",
            "Disrupções",
            "Tempo"
        ])

        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setStyleSheet(f"""
            QTableWidget {{
                background-color: {COLORS.input_bg};
                gridline-color: {COLORS.border};
                border-radius: 6px;
            }}
        """)
        table_group_layout.addWidget(self.table)
        table_layout.addWidget(self.table_group, 1)

        # Barra de botões de exportação
        self.export_group = QGroupBox("Exportação e Salvamento")
        self.export_group.setStyleSheet("QGroupBox { margin-top: 4px; padding-top: 20px; }")
        export_layout_buttons = QHBoxLayout(self.export_group)
        export_layout_buttons.setContentsMargins(12, 12, 12, 12)
        export_layout_buttons.setSpacing(10)

        self.save_png_btn = QPushButton("🖼️ Salvar Imagem (PNG)")
        self.save_png_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.save_png_btn.clicked.connect(self._export_plot_png)
        export_layout_buttons.addWidget(self.save_png_btn)

        self.save_vector_btn = QPushButton("📐 Exportar Vetorial (PDF/SVG)")
        self.save_vector_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.save_vector_btn.clicked.connect(self._export_plot_vector)
        export_layout_buttons.addWidget(self.save_vector_btn)

        self.export_csv_btn = QPushButton("📊 Exportar Dados (CSV)")
        self.export_csv_btn.setProperty("class", "primary")
        self.export_csv_btn.style().unpolish(self.export_csv_btn)
        self.export_csv_btn.style().polish(self.export_csv_btn)
        self.export_csv_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_csv_btn.clicked.connect(self._export_table_csv)
        export_layout_buttons.addWidget(self.export_csv_btn)

        table_layout.addWidget(self.export_group)

        # Monta o Splitter
        splitter.addWidget(chart_container)
        splitter.addWidget(table_container)
        splitter.setSizes([520, 480])

        layout.addWidget(splitter)

        self.tab_widget.addTab(tab, "📊 Gráficos")

        # Inicializa texto descritivo
        self._update_educational_text()

    def _build_raw_results_tab(self) -> None:
        """Constrói a aba de resultados brutos com tabela detalhada e explicações."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(12)

        # Cabeçalho explicativo
        header = QLabel(
            "Tabela com todos os valores numéricos brutos da simulação. "
            "Passe o mouse sobre o nome da coluna para ver a explicação detalhada."
        )
        header.setWordWrap(True)
        header.setStyleSheet(f"color: {COLORS.text_secondary}; font-size: 10px; padding: 4px;")
        layout.addWidget(header)

        # Tabela detalhada
        self.raw_table = QTableWidget()
        raw_columns = [
            ("Heurística", "heuristic_id"),
            ("Carga\n(Erlang)", "load"),
            ("Margem\n(dB)", "margin"),
            ("Processados", "services_processed"),
            ("Aceitos", "services_accepted"),
            ("Bloq.\nRecursos", "services_blocked_resources"),
            ("Bloq.\nQoT", "services_blocked_qot"),
            ("Rejeitados\nAgente", "services_rejected_by_agent"),
            ("Bit Rate\nSolicitado", "bit_rate_requested"),
            ("Bit Rate\nProvision.", "bit_rate_provisioned"),
            ("Disrupções", "disrupted_services"),
            ("Derrubados\nQoT", "services_dropped_qot"),
            ("Taxa Bloq.\nServiço", "service_blocking_rate"),
            ("Taxa\nServiço", "service_served_rate"),
            ("Taxa Bloq.\nBits", "bit_rate_blocking_rate"),
            ("Taxa\nDisrupções", "disrupted_services_rate"),
            ("Tempo\n(s)", "episode_time_s"),
        ]
        self._raw_column_keys = [key for _, key in raw_columns]
        self._raw_column_names = [name for name, _ in raw_columns]

        self.raw_table.setColumnCount(len(raw_columns))
        self.raw_table.setHorizontalHeaderLabels(self._raw_column_names)

        # Tooltips nos cabeçalhos
        for col_idx, (_, key) in enumerate(raw_columns):
            if key in METRIC_EXPLANATIONS:
                label, explanation = METRIC_EXPLANATIONS[key]
                item = self.raw_table.horizontalHeaderItem(col_idx)
                if item:
                    item.setToolTip(f"<b>{label}</b><br/><br/>{explanation}")

        self.raw_table.setAlternatingRowColors(True)
        self.raw_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.raw_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.raw_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.raw_table.horizontalHeader().setFixedHeight(48)
        self.raw_table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)
        self.raw_table.horizontalHeader().setStretchLastSection(True)
        self.raw_table.verticalHeader().setVisible(False)
        self.raw_table.setStyleSheet(f"""
            QTableWidget {{
                background-color: {COLORS.input_bg};
                gridline-color: {COLORS.border};
                border-radius: 6px;
            }}
        """)
        layout.addWidget(self.raw_table, 1)

        # Painel de explicação da métrica selecionada
        self.metric_explanation = QTextBrowser()
        self.metric_explanation.setMaximumHeight(120)
        self.metric_explanation.setFrameShape(QFrame.Shape.NoFrame)
        self.metric_explanation.setStyleSheet(f"""
            QTextBrowser {{
                background-color: {COLORS.surface};
                color: {COLORS.text};
                border: 1px solid {COLORS.border};
                border-radius: 6px;
                font-family: {FONT_FAMILY};
                font-size: 11px;
                padding: 10px;
            }}
        """)
        self.metric_explanation.setHtml(
            f'<p style="color: {COLORS.text_secondary};">'
            'Clique em uma coluna para ver a explicação detalhada da métrica.</p>'
        )
        self.raw_table.horizontalHeader().sectionClicked.connect(self._on_raw_column_clicked)
        layout.addWidget(self.metric_explanation)

        self.tab_widget.addTab(tab, "📋 Resultados Brutos")

    def _build_spectrum_tab(self) -> None:
        """Constrói a aba de visualização de espectro."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(12)

        # Cabeçalho explicativo
        header = QLabel(
            "Mapa de alocação espectral do último resultado de simulação. "
            "Cada quadrado representa um slot de frequência (12.5 GHz). "
            "Slots livres aparecem em cinza claro e slots ocupados são coloridos "
            "por serviço ativo."
        )
        header.setWordWrap(True)
        header.setStyleSheet(f"color: {COLORS.text_secondary}; font-size: 10px; padding: 4px;")
        layout.addWidget(header)

        # Importação tardia para evitar importação circular
        try:
            from optical_networking_gym_v2.gui.widgets.spectrum_viewer import SpectrumViewer
            self.spectrum_viewer = SpectrumViewer(self)
            layout.addWidget(self.spectrum_viewer, 1)
        except ImportError:
            placeholder = QLabel("Widget de espectro não disponível.")
            placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(placeholder, 1)
            self.spectrum_viewer = None

        self.tab_widget.addTab(tab, "🔲 Espectro")

    # ── Métodos de Atualização de Dados e Renderização ──────────────────

    def setup_controllers(self, results_manager: ResultsManager) -> None:
        """Injeta a referência do ResultsManager.

        Parameters
        ----------
        results_manager : ResultsManager
            Controlador central de agregação e parsing de dados.
        """
        self.results_manager = results_manager

    def update_results(self) -> None:
        """Atualiza a tabela e redesenha o gráfico com base nas novas simulações."""
        if not self.results_manager:
            return

        raw_results = self.results_manager.get_raw_results()
        if not raw_results:
            self.table.setRowCount(0)
            self.raw_table.setRowCount(0)
            self.plot_canvas.clear_canvas()
            return

        # 1. Popula a tabela resumida (aba Gráficos)
        from optical_networking_gym_v2.gui.models.run_config import HEURISTIC_CATALOG
        heuristic_names = {h.id: h.name for h in HEURISTIC_CATALOG}

        self.table.setRowCount(0)
        for res in raw_results:
            row_idx = self.table.rowCount()
            self.table.insertRow(row_idx)

            heur_id = res.get("heuristic_id", "unknown")
            heur_name = heuristic_names.get(heur_id, heur_id)
            load = res.get("load", 0.0)
            margin = res.get("margin", 0.0)
            status = res.get("status")

            if status == "error":
                blocking = "Erro"
                bit_blocking = "Erro"
                disruptions = "Erro"
                time_str = f"{res.get('episode_time_s', 0.0):.2f}s"
            else:
                blocking = f"{res.get('service_blocking_rate', 0.0) * 100:.2f}%"
                bit_blocking = f"{res.get('bit_rate_blocking_rate', 0.0) * 100:.2f}%"
                disruptions = str(res.get("disrupted_services", 0))
                time_str = f"{res.get('episode_time_s', 0.0):.2f}s"

            self.table.setItem(row_idx, 0, QTableWidgetItem(f"{load:.1f}"))
            self.table.setItem(row_idx, 1, QTableWidgetItem(f"{margin:.1f}"))
            self.table.setItem(row_idx, 2, QTableWidgetItem(heur_name))
            self.table.setItem(row_idx, 3, QTableWidgetItem(blocking))
            self.table.setItem(row_idx, 4, QTableWidgetItem(bit_blocking))
            self.table.setItem(row_idx, 5, QTableWidgetItem(disruptions))
            self.table.setItem(row_idx, 6, QTableWidgetItem(time_str))

        # 2. Popula a tabela bruta (aba Resultados Brutos)
        self._populate_raw_table(raw_results, heuristic_names)

        # 3. Atualiza o espectro com o último resultado que tenha snapshot
        self._update_spectrum_from_results(raw_results)

        # 4. Atualiza o gráfico atual
        self.update_plot()

    def _populate_raw_table(
        self,
        raw_results: list[dict],
        heuristic_names: dict[str, str],
    ) -> None:
        """Preenche a tabela de resultados brutos com todas as métricas."""
        self.raw_table.setRowCount(0)

        for res in raw_results:
            row_idx = self.raw_table.rowCount()
            self.raw_table.insertRow(row_idx)

            for col_idx, key in enumerate(self._raw_column_keys):
                if key == "heuristic_id":
                    heur_id = res.get("heuristic_id", "unknown")
                    val_str = heuristic_names.get(heur_id, heur_id)
                elif key in ("service_blocking_rate", "service_served_rate",
                             "bit_rate_blocking_rate", "disrupted_services_rate"):
                    raw_val = res.get(key, 0.0)
                    if res.get("status") == "error":
                        val_str = "Erro"
                    else:
                        val_str = f"{float(raw_val) * 100:.4f}%"
                elif key in ("bit_rate_requested", "bit_rate_provisioned"):
                    raw_val = res.get(key, 0.0)
                    if res.get("status") == "error":
                        val_str = "Erro"
                    else:
                        val_str = f"{float(raw_val):.2f}"
                elif key == "episode_time_s":
                    val_str = f"{res.get(key, 0.0):.3f}"
                elif key in ("load", "margin"):
                    val_str = f"{res.get(key, 0.0):.1f}"
                else:
                    raw_val = res.get(key, 0)
                    if res.get("status") == "error":
                        val_str = "Erro"
                    else:
                        val_str = str(raw_val)

                item = QTableWidgetItem(val_str)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.raw_table.setItem(row_idx, col_idx, item)

    def _update_spectrum_from_results(self, raw_results: list[dict]) -> None:
        """Extrai o snapshot de slots do último resultado bem-sucedido e exibe."""
        if self.spectrum_viewer is None:
            return

        # Procura o último resultado com snapshot de slots
        for res in reversed(raw_results):
            snapshot = res.get("slot_allocation_snapshot")
            if snapshot is not None and res.get("status") == "success":
                self._last_slot_allocation = snapshot
                self.spectrum_viewer.set_data(snapshot)
                return

        # Se nenhum resultado tem snapshot, limpa
        self.spectrum_viewer.set_data(None)

    def _on_raw_column_clicked(self, col_index: int) -> None:
        """Exibe a explicação detalhada da métrica ao clicar na coluna."""
        if 0 <= col_index < len(self._raw_column_keys):
            key = self._raw_column_keys[col_index]
            if key in METRIC_EXPLANATIONS:
                label, explanation = METRIC_EXPLANATIONS[key]
                self.metric_explanation.setHtml(
                    f'<h4 style="color: {COLORS.accent}; margin: 0 0 6px 0;">{label}</h4>'
                    f'<p style="margin: 0;">{explanation}</p>'
                )
            else:
                self.metric_explanation.setHtml(
                    f'<p style="color: {COLORS.text_secondary};">'
                    f'Coluna: {self._raw_column_names[col_index]}</p>'
                )

    def update_plot(self) -> None:
        """Renderiza o gráfico ativo na tela usando Matplotlib."""
        if not self.results_manager:
            return

        raw_results = self.results_manager.get_raw_results()
        if not raw_results:
            self.plot_canvas.clear_canvas()
            return

        success_results = [r for r in raw_results if r.get("status") == "success"]
        if not success_results:
            self.plot_canvas.clear_canvas()
            return

        from optical_networking_gym_v2.gui.models.run_config import HEURISTIC_CATALOG
        heuristic_names = {h.id: h.name for h in HEURISTIC_CATALOG}

        # Identifica quais parâmetros variaram nas tarefas bem-sucedidas
        loads_set = sorted(list(set(res.get("load", 0.0) for res in success_results)))
        margins_set = sorted(list(set(res.get("margin", 0.0) for res in success_results)))

        # Determina o eixo X dinamicamente
        sweep_param = "load"
        x_vals = loads_set
        x_label_title = "Carga da Rede (Erlang)"

        if len(loads_set) <= 1 and len(margins_set) > 1:
            sweep_param = "margin"
            x_vals = margins_set
            x_label_title = "Margem de Segurança (dB)"

        # Agrupa dados por heurística
        grouped = {}
        for res in success_results:
            heur_id = res.get("heuristic_id", "unknown")
            heur_name = heuristic_names.get(heur_id, heur_id)
            if heur_name not in grouped:
                grouped[heur_name] = []
            grouped[heur_name].append(res)

        # Ordena cada grupo pelo parâmetro do eixo X
        for h_name in grouped:
            grouped[h_name] = sorted(grouped[h_name], key=lambda r: float(r.get(sweep_param, 0.0)))

        chart_type = self.chart_combo.currentText()

        # Caso 1: Gráficos de Varredura (Linhas)
        if chart_type in ["Taxa de Bloqueio vs. Carga", "Bloqueio de Taxa de Bits vs. Carga", "Interrupções de Serviços vs. Carga"]:
            if len(x_vals) <= 1:
                metrics = {}
                for h_name, runs in grouped.items():
                    if runs:
                        if chart_type == "Taxa de Bloqueio vs. Carga":
                            metrics[h_name] = runs[0].get("service_blocking_rate", 0.0)
                        elif chart_type == "Bloqueio de Taxa de Bits vs. Carga":
                            metrics[h_name] = runs[0].get("bit_rate_blocking_rate", 0.0)
                        else:
                            metrics[h_name] = float(runs[0].get("disrupted_services", 0))

                metric_title = "Taxa de Bloqueio" if "Taxa de Bloqueio" in chart_type else ("Bloqueio de Bits" if "Bits" in chart_type else "Interrupções de Serviço")
                self.plot_canvas.plot_heuristics_comparison(metrics, metric_title)
            else:
                y_data = {}
                for h_name, runs in grouped.items():
                    if chart_type == "Taxa de Bloqueio vs. Carga":
                        y_data[h_name] = [r.get("service_blocking_rate", 0.0) for r in runs]
                    elif chart_type == "Bloqueio de Taxa de Bits vs. Carga":
                        y_data[h_name] = [r.get("bit_rate_blocking_rate", 0.0) for r in runs]
                    else:
                        y_data[h_name] = [float(r.get("disrupted_services", 0)) for r in runs]

                if chart_type == "Taxa de Bloqueio vs. Carga":
                    self.plot_canvas.plot_blocking_rate_vs_load(x_vals, y_data)
                elif chart_type == "Bloqueio de Taxa de Bits vs. Carga":
                    self.plot_canvas.plot_bit_rate_blocking_vs_load(x_vals, y_data)
                else:
                    self.plot_canvas.plot_disruptions_vs_load(x_vals, y_data)

                # Renomeia eixo X se o parâmetro varrido for a Margem
                self.plot_canvas.ax.set_xlabel(x_label_title)
                self.plot_canvas.draw()

        # Caso 2: Histograma de Modulações
        elif chart_type == "Histograma de Modulações":
            mod_names = ["BPSK", "QPSK", "8QAM", "16QAM", "32QAM", "64QAM"]
            mod_counts_by_heur = {}
            for h_name, runs in grouped.items():
                mod_counts_by_heur[h_name] = {m: 0 for m in mod_names}
                for run in runs:
                    hist = run.get("modulation_histogram", [])
                    for idx, m_name in enumerate(mod_names):
                        if idx < len(hist):
                            mod_counts_by_heur[h_name][m_name] += hist[idx]

            self.plot_canvas.plot_modulation_histogram(mod_counts_by_heur)

        # Caso 3: Comparação de Heurísticas por Tempo Médio
        elif chart_type == "Comparação de Heurísticas (Tempo Médio)":
            metrics = {}
            for h_name, runs in grouped.items():
                if runs:
                    avg_time = sum(r.get("episode_time_s", 0.0) for r in runs) / len(runs)
                    metrics[h_name] = avg_time
            self.plot_canvas.plot_heuristics_comparison(metrics, "Tempo Médio (s)")

        # Caso 4: Comparação de Heurísticas por Bloqueio Médio
        elif chart_type == "Comparação de Heurísticas (Bloqueio Médio)":
            metrics = {}
            for h_name, runs in grouped.items():
                if runs:
                    avg_blocking = sum(r.get("service_blocking_rate", 0.0) for r in runs) / len(runs)
                    metrics[h_name] = avg_blocking
            self.plot_canvas.plot_heuristics_comparison(metrics, "Bloqueio Médio (Fração)")

    def _on_chart_type_changed(self, *args) -> None:
        """Chamado quando a seleção do gráfico no combobox muda."""
        self.update_plot()
        self._update_educational_text()

    # ── Análise Teórica e Pedagógica ─────────────────────────────────────

    def _update_educational_text(self) -> None:
        """Modifica dinamicamente o texto informativo em português sobre o gráfico ativo."""
        chart_type = self.chart_combo.currentText()

        html_text = ""
        if chart_type == "Taxa de Bloqueio vs. Carga":
            html_text = f"""
                <h4 style="color: {COLORS.accent}; margin-top:0px; margin-bottom: 4px;">Taxa de Bloqueio vs. Carga</h4>
                <p style="margin: 0;"><b>O que significa:</b> Fração de chamadas rejeitadas por falta de recursos ou falha de QoT.
                Conforme a carga (Erlang) aumenta, o bloqueio sobe. 
                <b>O que observar:</b> Heurísticas que mitigam fragmentação ou distribuem melhor os fluxos (ex: Lowest Fragmentation) 
                costumam apresentar curvas mais baixas, demonstrando maior eficiência de rede.</p>
            """
        elif chart_type == "Bloqueio de Taxa de Bits vs. Carga":
            html_text = f"""
                <h4 style="color: {COLORS.accent}; margin-top:0px; margin-bottom: 4px;">Bloqueio de Taxa de Bits vs. Carga</h4>
                <p style="margin: 0;"><b>O que significa:</b> Fração do tráfego em Gbps bloqueada. Bloquear conexões grandes (400G) 
                prejudica mais a rede do que rejeitar conexões de 10G.
                <b>O que observar:</b> Avalia se os algoritmos penalizam serviços de alta taxa. Heurísticas inteligentes evitam o 
                bloqueio seletivo de demandas largas por fragmentação espectral.</p>
            """
        elif chart_type == "Interrupções de Serviços vs. Carga":
            html_text = f"""
                <h4 style="color: {COLORS.accent}; margin-top:0px; margin-bottom: 4px;">Interrupções de Serviços (Disrupções)</h4>
                <p style="margin: 0;"><b>O que significa:</b> Quantidade de canais já ativos que caíram devido ao aumento do ruído 
                não-linear (NLI) gerado pelo acionamento de novos circuitos adjacentes.
                <b>O que observar:</b> Algoritmos normais causam muitas disrupções. Algoritmos cientes de QoT (QoT-Aware) tendem a 
                manter este valor próximo de zero, preservando a estabilidade da rede óptica.</p>
            """
        elif chart_type == "Histograma de Modulações":
            html_text = f"""
                <h4 style="color: {COLORS.accent}; margin-top:0px; margin-bottom: 4px;">Utilização de Formatos de Modulação</h4>
                <p style="margin: 0;"><b>O que significa:</b> Frequência com que cada formato de modulação (BPSK a 64QAM) foi alocado.
                <b>O que observar:</b> Modulações eficientes (64QAM) reduzem o número de slots consumidos, mas exigem maior OSNR (alcance curto).
                Algoritmos ideais buscam modulações de alta eficiência sempre que o comprimento físico do caminho permite.</p>
            """
        elif chart_type == "Comparação de Heurísticas (Tempo Médio)":
            html_text = f"""
                <h4 style="color: {COLORS.accent}; margin-top:0px; margin-bottom: 4px;">Tempo de Computação (Complexidade)</h4>
                <p style="margin: 0;"><b>O que significa:</b> Tempo médio (em segundos) que cada heurística leva para alocar uma requisição.
                <b>O que observar:</b> Há um trade-off crítico. Heurísticas complexas (ex: busca em múltiplos caminhos e cálculo de 
                fragmentação) reduzem bloqueios na rede, porém exigem muito mais processamento do que algoritmos rápidos como o First-Fit.</p>
            """
        elif chart_type == "Comparação de Heurísticas (Bloqueio Médio)":
            html_text = f"""
                <h4 style="color: {COLORS.accent}; margin-top:0px; margin-bottom: 4px;">Média Global de Bloqueio</h4>
                <p style="margin: 0;"><b>O que significa:</b> Índice sumário que calcula o bloqueio médio de cada algoritmo somando 
                todas as cargas avaliadas.
                <b>O que observar:</b> É o ranking final das heurísticas para este cenário de teste. Ajuda a definir qual algoritmo 
                apresenta o melhor desempenho geral para planejamento de capacidade físico-espectral da topologia estudada.</p>
            """

        self.edu_view.setHtml(html_text)

    # ── Exportação de Arquivos ──────────────────────────────────────────

    def _export_plot_png(self) -> None:
        """Salva a imagem do gráfico ativo em PNG de alta resolução."""
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Salvar Gráfico em PNG",
            "",
            "Imagens PNG (*.png)"
        )
        if not filepath:
            return

        try:
            self.plot_canvas.fig.savefig(filepath, dpi=300)
            QMessageBox.information(self, "Sucesso", "Imagem PNG exportada com sucesso!")
        except Exception as e:
            QMessageBox.critical(self, "Erro", f"Falha ao salvar imagem:\n{str(e)}")

    def _export_plot_vector(self) -> None:
        """Salva o gráfico em formato vetorial (PDF ou SVG)."""
        filepath, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Salvar Gráfico Vetorial",
            "",
            "Documento PDF (*.pdf);;Gráfico Vetorial SVG (*.svg)"
        )
        if not filepath:
            return

        try:
            self.plot_canvas.fig.savefig(filepath)
            QMessageBox.information(self, "Sucesso", "Gráfico vetorial exportado com sucesso!")
        except Exception as e:
            QMessageBox.critical(self, "Erro", f"Falha ao salvar vetor:\n{str(e)}")

    def _export_table_csv(self) -> None:
        """Exporta os resultados formatados da tabela em formato CSV compatível."""
        if not self.results_manager or not self.results_manager.get_raw_results():
            QMessageBox.warning(self, "Aviso", "Não há resultados disponíveis para exportar.")
            return

        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Exportar Dados em CSV",
            "",
            "Arquivos CSV (*.csv)"
        )
        if not filepath:
            return

        try:
            self.results_manager.export_csv(Path(filepath))
            QMessageBox.information(self, "Sucesso", "Arquivo CSV exportado com sucesso!")
        except Exception as e:
            QMessageBox.critical(self, "Erro", f"Falha ao salvar dados em CSV:\n{str(e)}")

    # ── Persistência de Estado (GUIState) ───────────────────────────────

    def load_state(self, state: GUIState) -> None:
        """Carrega preferências da interface do estado.

        Parameters
        ----------
        state : GUIState
            Estado da GUI.
        """
        pass

    def update_state(self, state: GUIState) -> None:
        """Salva preferências da interface de volta para o estado.

        Parameters
        ----------
        state : GUIState
            Estado da GUI.
        """
        pass
