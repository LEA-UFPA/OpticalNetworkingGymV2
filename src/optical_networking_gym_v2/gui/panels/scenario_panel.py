"""Painel de Configuração do Cenário.

Permite configurar os parâmetros básicos do cenário de simulação, como
identificador, topologia, semente, caminhos mais curtos, recursos espectrais e
tamanho do episódio, exibindo detalhes técnicos da topologia selecionada.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QCheckBox,
    QGroupBox, QTextBrowser, QFrame, QSplitter, QPushButton
)

from optical_networking_gym_v2 import resolve_topology, TopologyModel
from optical_networking_gym_v2.gui.theme import COLORS, FONT_FAMILY, FONT_SIZE_SM
from optical_networking_gym_v2.gui.models.gui_config import GUIState
from optical_networking_gym_v2.gui.widgets.parameter_widget import ParameterWidget, ParameterHelpDialog


class ScenarioPanel(QWidget):
    """Painel da interface responsável pelas configurações de cenário e topologia.

    Contém os inputs com suporte a ajuda educacional e um painel lateral dinâmico
    com estatísticas detalhadas sobre a topologia física da rede óptica.
    """

    state_changed = Signal()  # Emitido quando algum parâmetro é alterado

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        # Layout principal horizontal usando um divisor (Splitter) para flexibilidade
        self.main_layout = QHBoxLayout(self)
        self.main_layout.setContentsMargins(12, 12, 12, 12)
        self.main_layout.setSpacing(16)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_layout.addWidget(splitter)

        # ── Coluna da Esquerda: Configuração ──────────────────────────────
        self.config_container = QWidget()
        config_layout = QVBoxLayout(self.config_container)
        config_layout.setContentsMargins(0, 0, 0, 0)
        config_layout.setSpacing(12)

        # Grupo: Parâmetros do Cenário
        self.params_group = QGroupBox("Parâmetros do Cenário")
        params_layout = QVBoxLayout(self.params_group)
        params_layout.setContentsMargins(12, 24, 12, 12)
        params_layout.setSpacing(10)

        # ID do Cenário
        self.scenario_id_widget = ParameterWidget(
            label_text="ID do Cenário",
            input_type="lineedit",
            default_value="custom_run",
            help_title="ID do Cenário",
            help_text=(
                "Um identificador único de texto para esta execução de simulação. "
                "Será utilizado para rotular os arquivos de log, dados exportados "
                "e relatórios de desempenho gerados pela ferramenta."
            )
        )
        self.scenario_id_widget.valueChanged.connect(self._on_changed)
        params_layout.addWidget(self.scenario_id_widget)

        # Topologia (QComboBox customizado para simular o layout do ParameterWidget)
        self.topology_row = QWidget()
        topo_row_layout = QHBoxLayout(self.topology_row)
        topo_row_layout.setContentsMargins(0, 4, 0, 4)
        topo_row_layout.setSpacing(8)

        topo_label = QLabel("Topologia Física")
        topo_label.setMinimumWidth(150)
        topo_label.setStyleSheet(f"font-family: {FONT_FAMILY}; font-size: 11px;")
        topo_row_layout.addWidget(topo_label)

        self.topology_combo = QComboBox()
        self.topology_combo.addItems([
            "germany50",
            "janos-us",
            "nobel-eu",
            "nobel-us",
            "nsfnet_chen",
            "ring_4"
        ])
        self.topology_combo.setCurrentText("nobel-eu")
        self.topology_combo.currentTextChanged.connect(self._on_topology_changed)
        topo_row_layout.addWidget(self.topology_combo, 1)

        # Botão de ajuda para topologia
        self.topo_help_btn = self._create_help_button(
            "Topologia Física",
            "A topologia física define o arranjo dos nós (cidades ou hubs) "
            "e os links de fibra óptica (arestas) que os interconectam.<br><br>"
            "Topologias disponíveis:<br>"
            "- <b>germany50</b>: Rede nacional da Alemanha com 50 nós e 88 links.<br>"
            "- <b>janos-us</b>: Rede representativa dos EUA com 26 nós e 42 links.<br>"
            "- <b>nobel-eu</b>: Rede europeia clássica de benchmark com 28 nós e 41 links.<br>"
            "- <b>nobel-us</b>: Rede norte-americana de benchmark com 14 nós e 21 links.<br>"
            "- <b>nsfnet_chen</b>: Rede NSFNET modificada com 14 nós e 21 links.<br>"
            "- <b>ring_4</b>: Topologia em anel simples com 4 nós (ideal para testes rápidos)."
        )
        topo_row_layout.addWidget(self.topo_help_btn)
        params_layout.addWidget(self.topology_row)

        # K-Shortest Paths
        self.k_paths_widget = ParameterWidget(
            label_text="K Caminhos (K-SP)",
            input_type="spinbox",
            default_value=3,
            min_value=1,
            max_value=20,
            help_title="K-Shortest Paths (K-SP)",
            help_text=(
                "Especifica o número de caminhos alternativos mais curtos (em distância física) "
                "que serão pré-calculados para cada par de origem e destino na rede.<br><br>"
                "Durante a simulação, as heurísticas e agentes de decisão buscam caminhos e "
                "alocam espectro dentre esta lista de K caminhos. Valores maiores de K expandem "
                "as opções de roteamento, mas elevam a complexidade de cálculo das restrições e "
                "o tempo de processamento."
            )
        )
        self.k_paths_widget.valueChanged.connect(self._on_topology_changed)
        params_layout.addWidget(self.k_paths_widget)

        # Recursos Espectrais
        self.spectrum_widget = ParameterWidget(
            label_text="Slots de Espectro",
            input_type="spinbox",
            default_value=320,
            min_value=10,
            max_value=1000,
            help_title="Slots de Espectro por Fibra",
            help_text=(
                "Representa a granularidade física da grade espectral flexível da fibra. "
                "Cada fibra óptica conecta links adjacentes e é dividida em N slots contíguos de frequência.<br><br>"
                "Por exemplo, se a fibra operar na Banda C inteira com largura total de 4 THz e "
                "slots de 12.5 GHz, teremos precisamente 320 slots de espectro. Canais ópticos de "
                "alta capacidade exigirão blocos contíguos desses slots."
            )
        )
        self.spectrum_widget.valueChanged.connect(self._on_changed)
        params_layout.addWidget(self.spectrum_widget)

        # Duração do Episódio
        self.episode_length_widget = ParameterWidget(
            label_text="Tamanho do Episódio",
            input_type="spinbox",
            default_value=1000,
            min_value=10,
            max_value=100000,
            help_title="Tamanho do Episódio",
            help_text=(
                "Número máximo de solicitações de tráfego que o simulador processará "
                "antes de encerrar o episódio de simulação atual.<br><br>"
                "No fim do episódio, estatísticas cumulativas (como taxa de bloqueio "
                "e fragmentação) são consolidadas. Valores maiores produzem médias estatísticas "
                "mais estáveis de desempenho a longo prazo."
            )
        )
        self.episode_length_widget.valueChanged.connect(self._on_changed)
        params_layout.addWidget(self.episode_length_widget)

        # Semente Aleatória e Checkbox
        self.seed_container = QWidget()
        seed_layout = QVBoxLayout(self.seed_container)
        seed_layout.setContentsMargins(0, 0, 0, 0)
        seed_layout.setSpacing(4)

        self.seed_widget = ParameterWidget(
            label_text="Semente (Seed)",
            input_type="spinbox",
            default_value=10,
            min_value=0,
            max_value=999999,
            help_title="Semente Aleatória",
            help_text=(
                "Valor numérico usado para inicializar o gerador de números pseudo-aleatórios (PRNG). "
                "Ele garante que a sequência exata de solicitações de serviço (origem, destino, taxa "
                "de bits e tempos de chegada/duração) seja idêntica entre simulações independentes.<br><br>"
                "Isso é crucial para comparar de forma justa o desempenho de diferentes heurísticas e "
                "algoritmos sob exatamente o mesmo cenário de estresse de tráfego."
            )
        )
        self.seed_widget.valueChanged.connect(self._on_changed)
        seed_layout.addWidget(self.seed_widget)

        self.use_seed_checkbox = QCheckBox("Garantir Reprodutibilidade (Usar Semente)")
        self.use_seed_checkbox.setChecked(True)
        self.use_seed_checkbox.setStyleSheet(f"font-size: {FONT_SIZE_SM}px; color: {COLORS.text_secondary}; margin-left: 154px;")
        self.use_seed_checkbox.toggled.connect(self._on_use_seed_toggled)
        seed_layout.addWidget(self.use_seed_checkbox)
        
        params_layout.addWidget(self.seed_container)

        config_layout.addWidget(self.params_group)
        config_layout.addStretch()

        # ── Coluna da Direita: Informações da Topologia ──────────────────
        self.topo_group = QGroupBox("Detalhes Técnicos da Topologia")
        topo_layout = QVBoxLayout(self.topo_group)
        topo_layout.setContentsMargins(12, 24, 12, 12)
        topo_layout.setSpacing(8)

        self.topo_details_view = QTextBrowser()
        self.topo_details_view.setFrameShape(QFrame.Shape.NoFrame)
        self.topo_details_view.setStyleSheet(f"""
            QTextBrowser {{
                background-color: {COLORS.input_bg};
                color: {COLORS.text};
                border: 1px solid {COLORS.border};
                border-radius: 6px;
                font-family: 'JetBrains Mono', 'Consolas', monospace;
                font-size: 11px;
                padding: 8px;
            }}
        """)
        topo_layout.addWidget(self.topo_details_view)

        # Adiciona os painéis ao Splitter
        splitter.addWidget(self.config_container)
        splitter.addWidget(self.topo_group)
        splitter.setSizes([380, 420])

        # Executa atualização inicial da topologia
        self._on_topology_changed()

    def _create_help_button(self, title: str, help_text: str) -> QPushButton:
        """Helper para criar botão de ajuda estilizado."""
        btn = QPushButton("?")
        btn.setToolTip("Ver explicação teórica sobre este parâmetro")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(f"""
            QPushButton {{
                min-width: 24px;
                max-width: 24px;
                min-height: 24px;
                max-height: 24px;
                border-radius: 12px;
                padding: 0px;
                background-color: {COLORS.surface_light};
                color: {COLORS.info};
                border: 1px solid {COLORS.border_light};
                font-weight: bold;
                font-size: 11px;
                font-family: {FONT_FAMILY};
            }}
            QPushButton:hover {{
                background-color: {COLORS.info};
                color: {COLORS.surface};
                border-color: {COLORS.info};
            }}
            QPushButton:pressed {{
                background-color: {COLORS.accent_dark};
            }}
        """)
        btn.clicked.connect(lambda: ParameterHelpDialog(title, help_text, self).exec())
        return btn

    def _on_use_seed_toggled(self, checked: bool) -> None:
        """Habilita ou desabilita o input da semente com base na checkbox."""
        self.seed_widget.setEnabled(checked)
        self._on_changed()

    def _on_changed(self, *args) -> None:
        """Informa a aplicação de mudanças nos parâmetros."""
        self.state_changed.emit()

    def _on_topology_changed(self, *args) -> None:
        """Carrega e exibe as estatísticas da topologia física de forma dinâmica."""
        topology_id = self.topology_combo.currentText()
        k_paths = int(self.k_paths_widget.value())

        try:
            topo_path = resolve_topology(topology_id)
            topo = TopologyModel.from_file(topo_path, k_paths=k_paths)
            
            # Calcula dados de distâncias físicas
            lengths = [link.length_km for link in topo.links]
            avg_len = sum(lengths) / len(lengths) if lengths else 0.0
            max_len = max(lengths) if lengths else 0.0
            min_len = min(lengths) if lengths else 0.0

            # Gera texto em HTML
            html = f"""
            <h3 style="color: {COLORS.accent}; margin-top:0px;">Topologia: {topology_id.upper()}</h3>
            <hr style="border: 0; border-top: 1px solid {COLORS.border};">
            <table style="width: 100%; border-collapse: collapse;">
                <tr><td style="color:{COLORS.text_secondary}; padding: 4px 0;">Número de Nós (Roteadores):</td><td style="text-align: right; font-weight: bold; color:{COLORS.success};">{topo.node_count}</td></tr>
                <tr><td style="color:{COLORS.text_secondary}; padding: 4px 0;">Número de Enlaces (Fibra):</td><td style="text-align: right; font-weight: bold; color:{COLORS.success};">{topo.link_count}</td></tr>
                <tr><td style="color:{COLORS.text_secondary}; padding: 4px 0;">Caminhos Roteados (Total):</td><td style="text-align: right; font-weight: bold; color:{COLORS.success};">{topo.path_count}</td></tr>
                <tr><td style="color:{COLORS.text_secondary}; padding: 4px 0;">K-Caminhos por Par:</td><td style="text-align: right; font-weight: bold; color:{COLORS.success};">{k_paths}</td></tr>
                <tr><td style="color:{COLORS.text_secondary}; padding: 4px 0;">Comp. Médio dos Enlaces:</td><td style="text-align: right; font-weight: bold;">{avg_len:.1f} km</td></tr>
                <tr><td style="color:{COLORS.text_secondary}; padding: 4px 0;">Enlace mais Curto:</td><td style="text-align: right; font-weight: bold;">{min_len:.1f} km</td></tr>
                <tr><td style="color:{COLORS.text_secondary}; padding: 4px 0;">Enlace mais Longo:</td><td style="text-align: right; font-weight: bold;">{max_len:.1f} km</td></tr>
            </table>
            
            <h4 style="color: {COLORS.info}; margin-bottom: 4px; margin-top: 16px;">Lista de Nós (Name &rarr; Index):</h4>
            <div style="color:{COLORS.text_secondary}; line-height: 1.4;">
                {", ".join(f"'{name}': {idx}" for name, idx in topo.node_index_by_name.items())}
            </div>

            <h4 style="color: {COLORS.info}; margin-bottom: 4px; margin-top: 16px;">Visualização Textual das Conexões:</h4>
            <table style="width: 100%; border-collapse: collapse; font-size: 10px;">
                <tr style="border-bottom: 1px solid {COLORS.border_light}; color: {COLORS.text_secondary};">
                    <th style="text-align: left; padding: 2px;">ID</th>
                    <th style="text-align: left; padding: 2px;">Origem</th>
                    <th style="text-align: left; padding: 2px;">Destino</th>
                    <th style="text-align: right; padding: 2px;">Comprimento</th>
                    <th style="text-align: right; padding: 2px;">Spans</th>
                </tr>
            """
            for link in topo.links[:25]:  # Limita para não inundar o painel
                html += f"""
                <tr style="border-bottom: 1px solid rgba(255,255,255,0.03);">
                    <td style="padding: 2px;">{link.id}</td>
                    <td style="padding: 2px;">{link.source_name}</td>
                    <td style="padding: 2px;">{link.target_name}</td>
                    <td style="text-align: right; padding: 2px;">{link.length_km:.1f} km</td>
                    <td style="text-align: right; padding: 2px;">{len(link.spans)}</td>
                </tr>
                """
            if len(topo.links) > 25:
                html += f"""
                <tr>
                    <td colspan="5" style="text-align: center; color: {COLORS.text_secondary}; font-style: italic; padding-top: 4px;">
                        ... e outros {len(topo.links) - 25} links.
                    </td>
                </tr>
                """
            html += "</table>"
            self.topo_details_view.setHtml(html)
        except Exception as e:
            self.topo_details_view.setHtml(
                f"<div style='color: {COLORS.accent}; font-weight: bold;'>"
                f"Erro ao carregar dados da topologia '{topology_id}':<br>{str(e)}</div>"
            )

        self._on_changed()

    def load_state(self, state: GUIState) -> None:
        """Preenche os componentes do painel com os dados obtidos do estado.

        Parameters
        ----------
        state : GUIState
            O estado atual contendo a configuração da GUI.
        """
        self.scenario_id_widget.setValue(state.scenario_id)
        
        index = self.topology_combo.findText(state.topology_id)
        if index >= 0:
            self.topology_combo.setCurrentIndex(index)
            
        self.k_paths_widget.setValue(state.k_paths)
        self.spectrum_widget.setValue(state.num_spectrum_resources)
        self.episode_length_widget.setValue(state.episode_length)
        
        self.use_seed_checkbox.setChecked(state.use_seed)
        self.seed_widget.setEnabled(state.use_seed)
        if state.seed is not None:
            self.seed_widget.setValue(state.seed)
            
        self._on_topology_changed()

    def update_state(self, state: GUIState) -> None:
        """Atualiza o estado global com os dados inseridos nos inputs deste painel.

        Parameters
        ----------
        state : GUIState
            O estado da GUI a ser atualizado.
        """
        state.scenario_id = str(self.scenario_id_widget.value())
        state.topology_id = self.topology_combo.currentText()
        state.k_paths = int(self.k_paths_widget.value())
        state.num_spectrum_resources = int(self.spectrum_widget.value())
        state.episode_length = int(self.episode_length_widget.value())
        
        state.use_seed = self.use_seed_checkbox.isChecked()
        if state.use_seed:
            state.seed = int(self.seed_widget.value())
        else:
            state.seed = None
