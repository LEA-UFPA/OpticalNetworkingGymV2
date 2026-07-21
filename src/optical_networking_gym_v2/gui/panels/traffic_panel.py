"""Painel de Configuração de Tráfego.

Permite configurar o perfil de tráfego da rede óptica (Estático vs. Dinâmico),
a carga da rede (Erlang), o tempo médio de ocupação das conexões e as taxas
de transmissão de bits solicitadas, com visualização em tempo real da distribuição.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QRadioButton,
    QButtonGroup, QCheckBox, QDoubleSpinBox, QFormLayout, QFrame, QSplitter, QLabel, QPushButton
)

from optical_networking_gym_v2.gui.theme import COLORS, FONT_FAMILY, FONT_SIZE_SM
from optical_networking_gym_v2.gui.models.gui_config import GUIState
from optical_networking_gym_v2.gui.widgets.plot_canvas import PlotCanvas
from optical_networking_gym_v2.gui.widgets.parameter_widget import ParameterWidget, ParameterHelpDialog


class TrafficPanel(QWidget):
    """Painel da interface gráfica responsável pelas configurações de perfil de tráfego.

    Oferece inputs para configurar taxa de chegada (carga), tempo de ocupação
    e uma grade para especificar probabilidades individuais de taxas de bits com
    gráfico de barras dinâmico de probabilidades de tráfego.
    """

    state_changed = Signal()  # Emitido quando as configurações de tráfego mudam

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        # Layout principal horizontal com divisor (Splitter)
        self.main_layout = QHBoxLayout(self)
        self.main_layout.setContentsMargins(12, 12, 12, 12)
        self.main_layout.setSpacing(16)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_layout.addWidget(splitter)

        # ── Coluna da Esquerda: Configurações de Tráfego ──────────────────
        self.config_container = QWidget()
        config_layout = QVBoxLayout(self.config_container)
        config_layout.setContentsMargins(0, 0, 0, 0)
        config_layout.setSpacing(12)

        # Grupo: Modo de Tráfego e Dinâmica
        self.mode_group = QGroupBox("Perfil de Tráfego")
        mode_layout = QVBoxLayout(self.mode_group)
        mode_layout.setContentsMargins(12, 24, 12, 12)
        mode_layout.setSpacing(10)

        # Modo (Dynamic vs. Static)
        mode_row = QHBoxLayout()
        mode_row.setSpacing(16)
        
        mode_label = QLabel("Modo de Tráfego:")
        mode_label.setMinimumWidth(120)
        mode_row.addWidget(mode_label)

        self.radio_dynamic = QRadioButton("Dinâmico (Dynamic)")
        self.radio_static = QRadioButton("Estático (Static)")
        self.radio_dynamic.setChecked(True)

        self.mode_button_group = QButtonGroup(self)
        self.mode_button_group.addButton(self.radio_dynamic)
        self.mode_button_group.addButton(self.radio_static)
        
        mode_row.addWidget(self.radio_dynamic)
        mode_row.addWidget(self.radio_static)
        mode_row.addStretch()

        # Botão de ajuda do modo de tráfego
        self.mode_help_btn = QPushButton("?")
        self.mode_help_btn.setToolTip("Ajuda teórica sobre os modos de tráfego")
        self.mode_help_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.mode_help_btn.setStyleSheet(f"""
            QPushButton {{
                min-width: 24px; max-width: 24px; min-height: 24px; max-height: 24px;
                border-radius: 12px; padding: 0px;
                background-color: {COLORS.surface_light}; color: {COLORS.info};
                border: 1px solid {COLORS.border_light}; font-weight: bold;
                font-size: 11px; font-family: {FONT_FAMILY};
            }}
            QPushButton:hover {{
                background-color: {COLORS.info}; color: {COLORS.surface}; border-color: {COLORS.info};
            }}
        """)
        self.mode_help_btn.clicked.connect(self._show_mode_help)
        mode_row.addWidget(self.mode_help_btn)
        mode_layout.addLayout(mode_row)

        # Separador interno
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"background-color: {COLORS.border}; max-height: 1px;")
        mode_layout.addWidget(sep)

        # Container para os parâmetros dinâmicos (Carga e Holding Time)
        self.dynamic_params_widget = QWidget()
        dynamic_form = QVBoxLayout(self.dynamic_params_widget)
        dynamic_form.setContentsMargins(0, 0, 0, 0)
        dynamic_form.setSpacing(10)

        # Carga da Rede (Erlang)
        self.load_widget = ParameterWidget(
            label_text="Carga de Tráfego (Erlang)",
            input_type="doublespinbox",
            default_value=300.0,
            min_value=1.0,
            max_value=2000.0,
            step=10.0,
            help_title="Carga de Tráfego (Erlang)",
            help_text=(
                "Representa a carga de tráfego simultâneo oferecido à rede óptica física.<br><br>"
                "Unidade de medida: <b>Erlang</b>. Uma carga de 1 Erlang representa um recurso "
                "ocupado continuamente por completo. Em simulações dinâmicas, a carga é definida pela relação:<br>"
                "<b>Carga = Taxa de Chegada (&lambda;) &times; Tempo de Retenção (&mu;)</b><br><br>"
                "Valores maiores de carga elevam a concorrência espectral nos links da topologia, "
                "aumentando as chances de bloqueio por falta de recursos."
            )
        )
        self.load_widget.valueChanged.connect(self._on_changed)
        dynamic_form.addWidget(self.load_widget)

        # Tempo Médio de Ocupação (Holding Time)
        self.holding_time_widget = ParameterWidget(
            label_text="Tempo de Retenção (s)",
            input_type="doublespinbox",
            default_value=10800.0,
            min_value=10.0,
            max_value=100000.0,
            step=100.0,
            help_title="Tempo de Retenção (Holding Time)",
            help_text=(
                "Média estatística do tempo de vida útil (tempo de retenção) de uma conexão óptica "
                "na rede em segundos, antes de ser devidamente desmontada e ter seu espectro liberado.<br><br>"
                "Assume-se uma distribuição exponencial para os tempos de ocupação de canais. "
                "Valores típicos de rede de operadoras ficam em torno de 10.800 segundos (3 horas)."
            )
        )
        self.holding_time_widget.valueChanged.connect(self._on_changed)
        dynamic_form.addWidget(self.holding_time_widget)

        mode_layout.addWidget(self.dynamic_params_widget)

        # Conecta sinal de mudança de modo
        self.radio_dynamic.toggled.connect(self._toggle_mode_visibility)
        self.radio_static.toggled.connect(self._toggle_mode_visibility)

        config_layout.addWidget(self.mode_group)

        # Grupo: Bit Rates e Pesos
        self.rates_group = QGroupBox("Probabilidades de Taxas de Transmissão (Bit Rates)")
        rates_layout = QVBoxLayout(self.rates_group)
        rates_layout.setContentsMargins(12, 24, 12, 12)
        rates_layout.setSpacing(8)

        # Grade de checkboxes e pesos para os 4 bit rates padrão
        self.rate_config_rows = []
        standard_rates = [10, 40, 100, 400]
        default_weights = [1.0, 1.0, 1.0, 1.0]

        for rate, weight in zip(standard_rates, default_weights):
            row_widget = QWidget()
            row_lay = QHBoxLayout(row_widget)
            row_lay.setContentsMargins(0, 2, 0, 2)
            row_lay.setSpacing(12)

            chk = QCheckBox(f"{rate} Gbps")
            chk.setChecked(True)
            chk.setMinimumWidth(120)
            chk.toggled.connect(self._on_rate_toggled)

            spin = QDoubleSpinBox()
            spin.setRange(0.01, 10.0)
            spin.setSingleStep(0.1)
            spin.setValue(weight)
            spin.setMinimumWidth(100)
            spin.valueChanged.connect(self._on_weight_changed)

            row_lay.addWidget(chk)
            row_lay.addWidget(spin)
            row_lay.addStretch()

            rates_layout.addWidget(row_widget)
            self.rate_config_rows.append((rate, chk, spin))

        config_layout.addWidget(self.rates_group)
        config_layout.addStretch()

        # ── Coluna da Direita: Gráfico de Distribuição ────────────────────
        self.plot_group = QGroupBox("Distribuição Probabilística de Tráfego")
        plot_layout = QVBoxLayout(self.plot_group)
        plot_layout.setContentsMargins(12, 24, 12, 12)

        self.plot_canvas = PlotCanvas(self, width=4.0, height=3.0)
        plot_layout.addWidget(self.plot_canvas)

        # Adiciona ao Splitter
        splitter.addWidget(self.config_container)
        splitter.addWidget(self.plot_group)
        splitter.setSizes([400, 400])

        # Renderiza o gráfico inicial
        self._update_probability_chart()

    def _show_mode_help(self) -> None:
        """Exibe popup explicativo em português sobre os perfis de tráfego."""
        help_text = (
            "<b>Dinâmico (Dynamic)</b>:<br>"
            "Os clientes chegam e partem de acordo com um processo de Poisson. Conexões são estabelecidas "
            "e liberadas periodicamente. Avalia a taxa de bloqueio dinâmico no regime transiente e estacionário.<br><br>"
            "<b>Estático (Static)</b>:<br>"
            "Os serviços chegam simultaneamente no instante inicial e nunca expiram. O objetivo é alocar "
            "recursos de espectro de forma incremental até que a capacidade limite de rede seja saturada, "
            "avaliando a eficiência de planejamento."
        )
        ParameterHelpDialog("Modos de Tráfego Óptico", help_text, self).exec()

    def _toggle_mode_visibility(self) -> None:
        """Mostra/oculta controles dinâmicos com base no rádio selecionado."""
        is_dynamic = self.radio_dynamic.isChecked()
        self.dynamic_params_widget.setVisible(is_dynamic)
        self._on_changed()

    def _on_rate_toggled(self, checked: bool) -> None:
        """Trata a ativação/desativação de um bit rate, atualizando controles associados."""
        # Garante que a spinbox fique desabilitada se a checkbox for desmarcada
        sender = self.sender()
        for _rate, chk, spin in self.rate_config_rows:
            if chk == sender:
                spin.setEnabled(checked)
                break
        self._update_probability_chart()
        self._on_changed()

    def _on_weight_changed(self, val: float) -> None:
        """Trata alterações de peso recalculando o gráfico."""
        self._update_probability_chart()
        self._on_changed()

    def _on_changed(self) -> None:
        """Notifica alteração de estado para a UI externa."""
        self.state_changed.emit()

    def _get_active_rates_and_probabilities(self) -> tuple[list[int], list[float]]:
        """Calcula taxas de bits ativas e normaliza os pesos para probabilidade (soma = 1.0)."""
        active_rates = []
        weights = []

        for rate, chk, spin in self.rate_config_rows:
            if chk.isChecked():
                active_rates.append(rate)
                weights.append(spin.value())

        if not weights:
            return [], []

        total_weight = sum(weights)
        probabilities = [w / total_weight for w in weights]
        return active_rates, probabilities

    def _update_probability_chart(self) -> None:
        """Atualiza a renderização gráfica no Canvas Matplotlib."""
        active_rates, probabilities = self._get_active_rates_and_probabilities()
        
        self.plot_canvas.fig.clear()
        ax = self.plot_canvas.fig.add_subplot(111)
        self.plot_canvas._apply_dark_theme(ax)

        if not active_rates:
            ax.text(
                0.5, 0.5, "Nenhuma Taxa de Bits Selecionada",
                color=COLORS.text_disabled, ha="center", va="center", transform=ax.transAxes,
                fontweight="bold", fontsize=12
            )
            self.plot_canvas.draw()
            return

        x_labels = [f"{rate}G" for rate in active_rates]
        
        # Desenha as barras de probabilidade
        bars = ax.bar(x_labels, probabilities, color=COLORS.accent, edgecolor=COLORS.border, width=0.4)
        
        # Exibe valores percentuais no topo das barras
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height*100:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center", va="bottom",
                color=COLORS.text, fontsize=8, weight='bold'
            )

        ax.set_title("Distribuição do Tráfego Solicitado")
        ax.set_xlabel("Taxas de Bits do Serviço")
        ax.set_ylabel("Probabilidade Ocorrida")
        ax.set_ylim(0, 1.15)  # Pequena folga para os rótulos de porcentagem

        self.plot_canvas.fig.tight_layout()
        self.plot_canvas.draw()

    def load_state(self, state: GUIState) -> None:
        """Preenche o painel com os dados de tráfego obtidos do estado global.

        Parameters
        ----------
        state : GUIState
            Estado da GUI com configurações de tráfego.
        """
        # Tráfego Estático ou Dinâmico
        if state.traffic_mode == "static":
            self.radio_static.setChecked(True)
        else:
            self.radio_dynamic.setChecked(True)
            
        self.load_widget.setValue(state.load)
        self.holding_time_widget.setValue(state.mean_holding_time)
        self._toggle_mode_visibility()

        # Configura checkboxes e pesos dos bit rates a partir do estado
        state_rates = state.bit_rates
        state_probs = state.bit_rate_probabilities

        # Se não há probabilidades definidas no estado, as distribui de forma uniforme
        if state_probs is None:
            state_probs = [1.0 / len(state_rates)] * len(state_rates)

        rate_prob_map = dict(zip(state_rates, state_probs))

        for rate, chk, spin in self.rate_config_rows:
            if rate in rate_prob_map:
                chk.setChecked(True)
                spin.setEnabled(True)
                # O peso na spinbox será aproximado pela probabilidade correspondente
                spin.setValue(rate_prob_map[rate] * 10)
            else:
                chk.setChecked(False)
                spin.setEnabled(False)
                spin.setValue(1.0)

        self._update_probability_chart()

    def update_state(self, state: GUIState) -> None:
        """Atualiza o estado global com os dados inseridos nas configurações de tráfego.

        Parameters
        ----------
        state : GUIState
            Estado da GUI a ser modificado.
        """
        state.traffic_mode = "static" if self.radio_static.isChecked() else "dynamic"
        state.load = float(self.load_widget.value())
        state.mean_holding_time = float(self.holding_time_widget.value())

        active_rates, probabilities = self._get_active_rates_and_probabilities()
        
        # Garante que exista ao menos uma taxa selecionada para evitar crash
        if not active_rates:
            # Caso extremo de segurança: seleciona 100 Gbps como fallback padrão
            active_rates = [100]
            probabilities = [1.0]

        state.bit_rates = active_rates
        state.bit_rate_probabilities = probabilities
