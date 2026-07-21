"""Painel de Qualidade de Transmissão (QoT) e Modulações.

Permite configurar restrições de QoT, margem de segurança, comportamento de
disrupção de serviços e os formatos de modulação aceitos na simulação, exibindo
uma tabela educacional de referência sobre eficiência espectral, OSNR mínima
e alcance máximo para cada formato.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QCheckBox,
    QGroupBox, QTextBrowser, QFrame, QSplitter, QPushButton, QSpinBox
)

from optical_networking_gym_v2.gui.theme import COLORS, FONT_FAMILY, FONT_SIZE_SM
from optical_networking_gym_v2.gui.models.gui_config import GUIState
from optical_networking_gym_v2.gui.widgets.parameter_widget import ParameterWidget, ParameterHelpDialog


class QoTPanel(QWidget):
    """Painel da interface responsável pelas configurações de QoT e modulações.

    Contém opções para margem de segurança (dB), restrição de QoT, monitoramento
    e descarte por disrupção, e seleção de formatos de modulação. Exibe no lado
    direito uma tabela teórica/educacional de referência.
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

        # ── Coluna da Esquerda: Configurações de QoT e Modulações ─────────
        self.config_container = QWidget()
        config_layout = QVBoxLayout(self.config_container)
        config_layout.setContentsMargins(0, 0, 0, 0)
        config_layout.setSpacing(12)

        # Grupo: Restrições de Qualidade de Transmissão
        self.qot_group = QGroupBox("Restrições de Qualidade de Transmissão (QoT)")
        qot_layout = QVBoxLayout(self.qot_group)
        qot_layout.setContentsMargins(12, 24, 12, 12)
        qot_layout.setSpacing(10)

        # Restrição de QoT (QComboBox)
        self.constraint_row = QWidget()
        constraint_row_layout = QHBoxLayout(self.constraint_row)
        constraint_row_layout.setContentsMargins(0, 4, 0, 4)
        constraint_row_layout.setSpacing(8)

        constraint_label = QLabel("Modelo de QoT")
        constraint_label.setMinimumWidth(150)
        constraint_label.setStyleSheet(f"font-family: {FONT_FAMILY}; font-size: 11px;")
        constraint_row_layout.addWidget(constraint_label)

        self.constraint_combo = QComboBox()
        self.constraint_combo.addItems(["ASE+NLI", "DIST"])
        self.constraint_combo.setCurrentText("ASE+NLI")
        self.constraint_combo.currentTextChanged.connect(self._on_changed)
        constraint_row_layout.addWidget(self.constraint_combo, 1)

        # Botão de ajuda para modelo de QoT
        self.constraint_help_btn = self._create_help_button(
            "Modelo de Restrição de QoT",
            "Define o modelo matemático de avaliação da Qualidade de Transmissão:<br><br>"
            "- <b>ASE+NLI</b>: Modelo físico completo Banda-C que calcula em tempo real o "
            "ruído linear de Emissão Espontânea Amplificada (ASE) e a Intermodulação "
            "Não-Linear (NLI) por Efeito Kerr. Garante alta fidelidade física.<br>"
            "- <b>DIST</b>: Abordagem simplificada baseada puramente na distância geométrica do "
            "caminho físico. O sinal é considerado viável se o comprimento total do caminho for "
            "menor ou igual ao limite de alcance da modulação adotada."
        )
        constraint_row_layout.addWidget(self.constraint_help_btn)
        qot_layout.addWidget(self.constraint_row)

        # Margem de Segurança (dB)
        self.margin_widget = ParameterWidget(
            label_text="Margem de Sistema (dB)",
            input_type="doublespinbox",
            default_value=0.0,
            min_value=0.0,
            max_value=10.0,
            step=0.1,
            help_title="Margem de Segurança (System Margin)",
            help_text=(
                "Margem de penalidade adicional (em decibéis) adicionada ao limiar de OSNR requerida "
                "por cada formato de modulação.<br><br>"
                "Em redes reais, margens de segurança (geralmente entre 1.0 dB e 3.0 dB) são exigidas "
                "para absorver degradações de envelhecimento da fibra, flutuações de temperatura nos EDFAs, "
                "reparos de emendas e desalinhamentos de polarização ao longo da vida útil da infraestrutura."
            )
        )
        self.margin_widget.valueChanged.connect(self._on_changed)
        qot_layout.addWidget(self.margin_widget)

        # Modulações a Considerar
        self.consider_container = QWidget()
        consider_layout = QHBoxLayout(self.consider_container)
        consider_layout.setContentsMargins(0, 4, 0, 4)
        consider_layout.setSpacing(8)

        self.limit_mod_checkbox = QCheckBox("Limitar Modulações")
        self.limit_mod_checkbox.setMinimumWidth(150)
        self.limit_mod_checkbox.setStyleSheet(f"font-family: {FONT_FAMILY}; font-size: 11px;")
        self.limit_mod_checkbox.toggled.connect(self._on_limit_toggled)
        consider_layout.addWidget(self.limit_mod_checkbox)

        self.mod_count_spin = QSpinBox()
        self.mod_count_spin.setMinimum(1)
        self.mod_count_spin.setMaximum(6)
        self.mod_count_spin.setValue(6)
        self.mod_count_spin.setEnabled(False)
        self.mod_count_spin.valueChanged.connect(self._on_changed)
        consider_layout.addWidget(self.mod_count_spin, 1)

        self.consider_help_btn = self._create_help_button(
            "Modulações a Considerar",
            "Determina a estratégia de busca espectral no simulador:<br><br>"
            "Se habilitado, restringe o número máximo de formatos de modulação candidatos "
            "que o algoritmo avaliará (por exemplo, testar apenas as top N modulações com maior "
            "eficiência espectral). Se desabilitado, todos os formatos de modulação ativos na "
            "lista do catálogo serão testados sequencialmente para encontrar a melhor alocação."
        )
        consider_layout.addWidget(self.consider_help_btn)
        qot_layout.addWidget(self.consider_container)

        # Grupo secundário: Monitoramento de Disrupção
        self.disruption_group = QGroupBox("Gerenciamento de Disrupção de Canal")
        self.disruption_group.setStyleSheet(f"QGroupBox {{ margin-top: 8px; }}")
        disruption_layout = QVBoxLayout(self.disruption_group)
        disruption_layout.setContentsMargins(12, 20, 12, 12)
        disruption_layout.setSpacing(10)

        # Medir disrupções
        self.measure_disruptions_check = QCheckBox("Monitorar Disrupções (QoT-Aware)")
        self.measure_disruptions_check.setStyleSheet(f"font-family: {FONT_FAMILY}; font-size: 11px;")
        self.measure_disruptions_check.toggled.connect(self._on_changed)
        disruption_layout.addWidget(self.measure_disruptions_check)

        # Derrubar canal por disrupção
        self.drop_on_disruption_check = QCheckBox("Derrubar Canal sob Degradadação de QoT")
        self.drop_on_disruption_check.setStyleSheet(f"font-family: {FONT_FAMILY}; font-size: 11px;")
        self.drop_on_disruption_check.toggled.connect(self._on_changed)
        disruption_layout.addWidget(self.drop_on_disruption_check)

        # Grupo: Modulações Disponíveis
        self.mods_catalog_group = QGroupBox("Formatos de Modulação Ativos")
        mods_layout = QVBoxLayout(self.mods_catalog_group)
        mods_layout.setContentsMargins(12, 24, 12, 12)
        mods_layout.setSpacing(8)

        self.mod_checkboxes: dict[str, QCheckBox] = {}
        mod_names = ["BPSK", "QPSK", "8QAM", "16QAM", "32QAM", "64QAM"]
        for mod_name in mod_names:
            cb = QCheckBox(mod_name)
            cb.setChecked(True)
            cb.setStyleSheet(f"font-family: {FONT_FAMILY}; font-size: 11px;")
            cb.toggled.connect(self._on_changed)
            self.mod_checkboxes[mod_name] = cb
            mods_layout.addWidget(cb)

        config_layout.addWidget(self.qot_group)
        config_layout.addWidget(self.disruption_group)
        config_layout.addWidget(self.mods_catalog_group)
        config_layout.addStretch()

        # ── Coluna da Direita: Referência Teórica sobre Modulação ─────────
        self.edu_group = QGroupBox("Catálogo Educacional de Modulação")
        edu_layout = QVBoxLayout(self.edu_group)
        edu_layout.setContentsMargins(12, 24, 12, 12)
        edu_layout.setSpacing(8)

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
                padding: 12px;
                line-height: 1.4;
            }}
        """)
        
        self.edu_view.setHtml(f"""
            <h3 style="color: {COLORS.accent}; margin-top:0px;">Estudo Teórico: Modulações Ópticas</h3>
            <hr style="border: 0; border-top: 1px solid {COLORS.border}; margin-bottom: 12px;">
            
            <p>Em redes ópticas elásticas (EONs), o formato de modulação é escolhido dinamicamente de acordo 
            com o comprimento do caminho. Formatos de ordem mais alta (ex: 64QAM) transmitem mais bits por símbolo, 
            economizando espectro, mas exigem maior qualidade de sinal (OSNR) e sofrem com alcance físico reduzido.</p>
            
            <table style="width: 100%; border-collapse: collapse; margin-top: 12px; margin-bottom: 12px;">
                <thead>
                    <tr style="border-bottom: 2px solid {COLORS.border}; color: {COLORS.info}; font-weight: bold; font-size: 10px;">
                        <th style="text-align: left; padding: 6px 4px;">Formato</th>
                        <th style="text-align: center; padding: 6px 4px;">Eficiência<br>(bits/simb)</th>
                        <th style="text-align: center; padding: 6px 4px;">OSNR Mín.<br>(dB)</th>
                        <th style="text-align: right; padding: 6px 4px;">Alcance Máx.<br>(km)</th>
                    </tr>
                </thead>
                <tbody>
                    <tr style="border-bottom: 1px solid rgba(255,255,255,0.05);">
                        <td style="padding: 6px 4px; font-weight: bold; color: {COLORS.text};">BPSK</td>
                        <td style="text-align: center; padding: 6px 4px;">1</td>
                        <td style="text-align: center; padding: 6px 4px; color: {COLORS.success};">5.0</td>
                        <td style="text-align: right; padding: 6px 4px; font-weight: bold;">4000</td>
                    </tr>
                    <tr style="border-bottom: 1px solid rgba(255,255,255,0.05);">
                        <td style="padding: 6px 4px; font-weight: bold; color: {COLORS.text};">QPSK</td>
                        <td style="text-align: center; padding: 6px 4px;">2</td>
                        <td style="text-align: center; padding: 6px 4px; color: {COLORS.success};">8.5</td>
                        <td style="text-align: right; padding: 6px 4px; font-weight: bold;">2000</td>
                    </tr>
                    <tr style="border-bottom: 1px solid rgba(255,255,255,0.05);">
                        <td style="padding: 6px 4px; font-weight: bold; color: {COLORS.text};">8QAM</td>
                        <td style="text-align: center; padding: 6px 4px;">3</td>
                        <td style="text-align: center; padding: 6px 4px; color: {COLORS.warning};">12.6</td>
                        <td style="text-align: right; padding: 6px 4px; font-weight: bold;">1000</td>
                    </tr>
                    <tr style="border-bottom: 1px solid rgba(255,255,255,0.05);">
                        <td style="padding: 6px 4px; font-weight: bold; color: {COLORS.text};">16QAM</td>
                        <td style="text-align: center; padding: 6px 4px;">4</td>
                        <td style="text-align: center; padding: 6px 4px; color: {COLORS.warning};">15.0</td>
                        <td style="text-align: right; padding: 6px 4px; font-weight: bold;">500</td>
                    </tr>
                    <tr style="border-bottom: 1px solid rgba(255,255,255,0.05);">
                        <td style="padding: 6px 4px; font-weight: bold; color: {COLORS.text};">32QAM</td>
                        <td style="text-align: center; padding: 6px 4px;">5</td>
                        <td style="text-align: center; padding: 6px 4px; color: {COLORS.accent};">18.6</td>
                        <td style="text-align: right; padding: 6px 4px; font-weight: bold;">250</td>
                    </tr>
                    <tr style="border-bottom: 1px solid rgba(255,255,255,0.05);">
                        <td style="padding: 6px 4px; font-weight: bold; color: {COLORS.text};">64QAM</td>
                        <td style="text-align: center; padding: 6px 4px;">6</td>
                        <td style="text-align: center; padding: 6px 4px; color: {COLORS.accent};">21.0</td>
                        <td style="text-align: right; padding: 6px 4px; font-weight: bold;">125</td>
                    </tr>
                </tbody>
            </table>
            
            <h4 style="color: {COLORS.info}; margin-bottom: 4px; margin-top: 14px;">Compromisso de Roteamento e Modulação (RMLSA):</h4>
            <p>1. <b>Eficiência Espectral</b>: Modulações de alta ordem (como 64QAM) transmitem mais bits no mesmo slot, reduzindo o tráfego bloqueado por recursos espectrais insuficientes.<br>
            2. <b>Sensibilidade ao Ruído</b>: Formatos mais eficientes possuem constelações mais densas (pontos mais próximos), tornando-os vulneráveis ao ruído linear ASE e aos efeitos não-lineares (NLI).<br>
            3. <b>Alcance Físico</b>: A restrição de QoT descarta modulações cuja OSNR do canal seja inferior ao limiar exigido, impondo um alcance de distância máximo efetivo.</p>
        """)
        edu_layout.addWidget(self.edu_view)

        # Adiciona ao Splitter
        splitter.addWidget(self.config_container)
        splitter.addWidget(self.edu_group)
        splitter.setSizes([380, 420])

    def _create_help_button(self, title: str, help_text: str) -> QPushButton:
        """Cria um botão de ajuda estilizado com tooltip."""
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

    def _on_limit_toggled(self, checked: bool) -> None:
        """Habilita ou desabilita o spinbox de contagem de modulações."""
        self.mod_count_spin.setEnabled(checked)
        self._on_changed()

    def _on_changed(self, *args) -> None:
        """Informa a aplicação de mudanças nos parâmetros."""
        self.state_changed.emit()

    def load_state(self, state: GUIState) -> None:
        """Preenche o painel com as configurações do estado global.

        Parameters
        ----------
        state : GUIState
            Estado atual da GUI.
        """
        # Modelo de restrição QoT
        index = self.constraint_combo.findText(state.qot_constraint)
        if index >= 0:
            self.constraint_combo.setCurrentIndex(index)

        # Margem
        self.margin_widget.setValue(state.margin)

        # Modulações a considerar
        if state.modulations_to_consider is not None:
            self.limit_mod_checkbox.setChecked(True)
            self.mod_count_spin.setEnabled(True)
            self.mod_count_spin.setValue(state.modulations_to_consider)
        else:
            self.limit_mod_checkbox.setChecked(False)
            self.mod_count_spin.setEnabled(False)
            self.mod_count_spin.setValue(6)

        # Disrupções
        self.measure_disruptions_check.setChecked(state.measure_disruptions)
        self.drop_on_disruption_check.setChecked(state.drop_on_disruption)

        # Checkboxes das modulações do catálogo
        for mod_name, cb in self.mod_checkboxes.items():
            cb.setChecked(mod_name in state.modulations)

    def update_state(self, state: GUIState) -> None:
        """Exporta os valores do painel de volta para a estrutura de estado global.

        Parameters
        ----------
        state : GUIState
            Estado da GUI que será atualizado.
        """
        state.qot_constraint = self.constraint_combo.currentText()
        state.margin = float(self.margin_widget.value())

        if self.limit_mod_checkbox.isChecked():
            state.modulations_to_consider = int(self.mod_count_spin.value())
        else:
            state.modulations_to_consider = None

        state.measure_disruptions = self.measure_disruptions_check.isChecked()
        state.drop_on_disruption = self.drop_on_disruption_check.isChecked()

        # Coleta modulações ativas
        active_mods = []
        for mod_name, cb in self.mod_checkboxes.items():
            if cb.isChecked():
                active_mods.append(mod_name)
        state.modulations = active_mods
