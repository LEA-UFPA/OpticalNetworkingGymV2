"""Painel de Configurações Físicas da Rede Óptica.

Permite configurar os parâmetros da camada física de transmissão, como
comprimento de span, atenuação, figura de ruído do amplificador, largura de canal,
grade espectral e potência de lançamento.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QTextBrowser, QFrame, QSplitter
)

from optical_networking_gym_v2.gui.theme import COLORS, FONT_FAMILY, FONT_SIZE_SM
from optical_networking_gym_v2.gui.models.gui_config import GUIState
from optical_networking_gym_v2.gui.widgets.parameter_widget import ParameterWidget


class PhysicsPanel(QWidget):
    """Painel da interface responsável pelos parâmetros da camada física.

    Contém formulários para ajustes do modelo de Qualidade de Transmissão (QoT)
    e um painel de referência teórica sobre atenuação e ruído não-linear.
    """

    state_changed = Signal()  # Emitido quando algum parâmetro é alterado

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        # Layout principal horizontal com divisor (Splitter)
        self.main_layout = QHBoxLayout(self)
        self.main_layout.setContentsMargins(12, 12, 12, 12)
        self.main_layout.setSpacing(16)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_layout.addWidget(splitter)

        # ── Coluna da Esquerda: Configuração Física ────────────────────────
        self.config_container = QWidget()
        config_layout = QVBoxLayout(self.config_container)
        config_layout.setContentsMargins(0, 0, 0, 0)
        config_layout.setSpacing(12)

        self.physics_group = QGroupBox("Parâmetros de Transmissão Física")
        params_layout = QVBoxLayout(self.physics_group)
        params_layout.setContentsMargins(12, 24, 12, 12)
        params_layout.setSpacing(10)

        # Comprimento Máximo de Span
        self.max_span_widget = ParameterWidget(
            label_text="Comprimento de Span (km)",
            input_type="doublespinbox",
            default_value=80.0,
            min_value=10.0,
            max_value=200.0,
            step=1.0,
            help_title="Comprimento Máximo de Span",
            help_text=(
                "Representa a distância máxima permitida (em quilômetros) entre amplificadores ópticos "
                "ao longo de uma fibra. Enlaces de fibra com comprimento total superior a este valor "
                "são subdivididos de forma homogênea em múltiplos 'spans' ópticos.<br><br>"
                "Por exemplo, um enlace de 200 km com limite de span de 80 km será dividido em 3 spans "
                "de aproximadamente 66.7 km, com amplificadores instalados nas interfaces intermediárias "
                "para compensar exatamente a atenuação acumulada em cada trecho."
            )
        )
        self.max_span_widget.valueChanged.connect(self._on_changed)
        params_layout.addWidget(self.max_span_widget)

        # Atenuação Linear (dB/km)
        self.attenuation_widget = ParameterWidget(
            label_text="Atenuação (dB/km)",
            input_type="doublespinbox",
            default_value=0.2,
            min_value=0.01,
            max_value=1.0,
            step=0.01,
            help_title="Atenuação de Fibra Óptica",
            help_text=(
                "Especifica a taxa constante de perda de potência óptica linear (em dB por quilômetro) "
                "devido a fenômenos físicos como o espalhamento Rayleigh e absorção molecular na fibra de sílica.<br><br>"
                "Em redes monomodo padrão (SMF) operando na janela de 1550 nm (Banda C), o valor típico "
                "é de aproximadamente 0.2 dB/km. Quanto maior este parâmetro, mais atenuado o sinal "
                "chegará ao receptor ou ao próximo estágio de amplificação, reduzindo a OSNR."
            )
        )
        self.attenuation_widget.valueChanged.connect(self._on_changed)
        params_layout.addWidget(self.attenuation_widget)

        # Figura de Ruído do Amplificador (dB)
        self.noise_figure_widget = ParameterWidget(
            label_text="Figura de Ruído (dB)",
            input_type="doublespinbox",
            default_value=4.5,
            min_value=0.0,
            max_value=15.0,
            step=0.1,
            help_title="Figura de Ruído do EDFA (Noise Figure)",
            help_text=(
                "Quantifica a degradação da Relação Sinal-Ruído Óptica (OSNR) gerada pela introdução "
                "de Emissão Espontânea Amplificada (ASE) em amplificadores de fibra dopada com Érbio (EDFA).<br><br>"
                "Valores menores representam amplificadores de maior qualidade física que inserem menos ruído "
                "de fundo na linha. O valor padrão de benchmark acadêmico é 4.5 dB."
            )
        )
        self.noise_figure_widget.valueChanged.connect(self._on_changed)
        params_layout.addWidget(self.noise_figure_widget)

        # Largura de Canal (GHz)
        self.channel_width_widget = ParameterWidget(
            label_text="Largura de Canal (GHz)",
            input_type="doublespinbox",
            default_value=12.5,
            min_value=1.0,
            max_value=200.0,
            step=0.5,
            help_title="Largura Espectral de Canal",
            help_text=(
                "Representa a porção espectral nominal requerida pela portadora óptica para transmitir "
                "sinais modulados sem gerar interferência intercanal severa.<br><br>"
                "Em grades flexíveis, a largura ocupada pelo canal costuma ser um múltiplo da largura do "
                "slot básico (ex: canal de 50 GHz necessita de 4 slots de 12.5 GHz)."
            )
        )
        self.channel_width_widget.valueChanged.connect(self._on_changed)
        params_layout.addWidget(self.channel_width_widget)

        # Largura do Slot de Frequência (GHz)
        self.slot_bandwidth_widget = ParameterWidget(
            label_text="Largura do Slot (GHz)",
            input_type="doublespinbox",
            default_value=12.5,
            min_value=1.0,
            max_value=100.0,
            step=0.5,
            help_title="Largura do Slot de Frequência",
            help_text=(
                "Define o tamanho granular elementar (em GHz) do fatiamento de espectro (Flexible Grid). "
                "A banda da fibra óptica é particionada em canais constituídos por um ou mais slots adjacentes.<br><br>"
                "O padrão UIT-T G.694.1 adota slots de 12.5 GHz para redes flexíveis elásticas (EONs)."
            )
        )
        self.slot_bandwidth_widget.valueChanged.connect(self._on_changed)
        params_layout.addWidget(self.slot_bandwidth_widget)

        # Potência de Lançamento (dBm)
        self.launch_power_widget = ParameterWidget(
            label_text="Potência de Lançamento (dBm)",
            input_type="doublespinbox",
            default_value=0.0,
            min_value=-15.0,
            max_value=15.0,
            step=0.1,
            help_title="Potência de Lançamento do Sinal",
            help_text=(
                "Potência óptica injetada por canal nas fibras de transmissão (em decibéis-miliwatts).<br><br>"
                "Há um compromisso crítico de design físico (trade-off):<br>"
                "- <b>Potências muito baixas</b> sofrem intensamente com o ruído ASE dos amplificadores.<br>"
                "- <b>Potências muito altas</b> excitam os efeitos não-lineares da fibra (efeito Kerr), "
                "gerando ruído de Intermodulação Não-Linear (NLI).<br><br>"
                "A potência ótima maximiza a OSNR total minimizando ambos os ruídos conjugados."
            )
        )
        self.launch_power_widget.valueChanged.connect(self._on_changed)
        params_layout.addWidget(self.launch_power_widget)

        config_layout.addWidget(self.physics_group)
        config_layout.addStretch()

        # ── Coluna da Direita: Referência de Efeitos Físicos ──────────────
        self.edu_group = QGroupBox("Modelagem Teórica da Camada Física")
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
                line-height: 1.5;
            }}
        """)
        self.edu_view.setHtml(f"""
            <h3 style="color: {COLORS.accent}; margin-top:0px;">Degradações de Sinal Óptico</h3>
            <hr style="border: 0; border-top: 1px solid {COLORS.border}; margin-bottom: 12px;">
            
            <p>Em sistemas ópticos de alta velocidade, a viabilidade de estabelecer uma conexão é ditada pela 
            <b>Qualidade de Transmissão (QoT)</b>. O simulador calcula em tempo real o acúmulo de ruído para 
            garantir que a Relação Sinal-Ruído Óptica (OSNR) atenda aos requisitos mínimos de taxa de erro de bit (BER).</p>
            
            <h4 style="color: {COLORS.info}; margin-bottom: 4px; margin-top: 14px;">1. Ruído ASE (Linear)</h4>
            <p>À medida que a luz viaja pelo núcleo do vidro de sílica, ela sofre atenuação linear devido a perdas por espalhamento e absorção. 
            Amplificadores EDFAs de linha compensam essa perda periódica introduzindo ganho óptico. Contudo, 
            o mecanismo de emissão espontânea amplificada (ASE) inevitavelmente adiciona ruído aditivo. A potência de ruído ASE acumulada 
            cresce linearmente com a contagem de spans.</p>
            
            <h4 style="color: {COLORS.info}; margin-bottom: 4px; margin-top: 14px;">2. Ruído NLI (Não-Linear)</h4>
            <p>O índice de refração do vidro varia de acordo com a intensidade da potência elétrica trafegando na fibra (Efeito Kerr). 
            Em altas densidades de potência espectral, canais adjacentes interagem gerando <b>Interferência Não-Linear (NLI)</b>. 
            A NLI é modelada como um ruído gaussiano aditivo que degrada severamente a OSNR do canal.</p>
            
            <h4 style="color: {COLORS.info}; margin-bottom: 4px; margin-top: 14px;">3. Otimização da OSNR</h4>
            <p>A OSNR efetiva ao receptor é dada por:</p>
            <div style="background-color: {COLORS.surface_light}; padding: 8px; border-radius: 4px; text-align: center; font-family: monospace; font-weight: bold; margin: 8px 0;">
                OSNR &asymp; P_s / (P_ASE + P_NLI)
            </div>
            <p>Onde <i>P_s</i> é a potência do sinal, <i>P_ASE</i> é independente do sinal (ruído de fundo dos EDFAs) e <i>P_NLI</i> é proporcional 
            ao cubo da potência do sinal. Assim, existe uma potência de lançamento ótima que maximiza o alcance físico dos canais.</p>
        """)
        edu_layout.addWidget(self.edu_view)

        # Adiciona ao Splitter
        splitter.addWidget(self.config_container)
        splitter.addWidget(self.edu_group)
        splitter.setSizes([380, 420])

    def _on_changed(self, *args) -> None:
        """Sinaliza que as configurações físicas foram modificadas."""
        self.state_changed.emit()

    def load_state(self, state: GUIState) -> None:
        """Preenche o painel com as configurações físicas obtidas do estado global.

        Parameters
        ----------
        state : GUIState
            Estado da GUI que contém as configurações físicas de transmissão.
        """
        self.max_span_widget.setValue(state.max_span_length_km)
        self.attenuation_widget.setValue(state.default_attenuation_db_per_km)
        self.noise_figure_widget.setValue(state.default_noise_figure_db)
        self.channel_width_widget.setValue(state.channel_width)
        
        # Converte frequência de Hz para GHz para exibição amigável na UI
        self.slot_bandwidth_widget.setValue(state.frequency_slot_bandwidth / 1e9)
        self.launch_power_widget.setValue(state.launch_power_dbm)

    def update_state(self, state: GUIState) -> None:
        """Exporta os valores do painel de volta para a estrutura de estado global.

        Parameters
        ----------
        state : GUIState
            Estado da GUI que será atualizado.
        """
        state.max_span_length_km = float(self.max_span_widget.value())
        state.default_attenuation_db_per_km = float(self.attenuation_widget.value())
        state.default_noise_figure_db = float(self.noise_figure_widget.value())
        state.channel_width = float(self.channel_width_widget.value())
        
        # Converte frequência de GHz de volta para Hz para o simulador
        state.frequency_slot_bandwidth = float(self.slot_bandwidth_widget.value()) * 1e9
        state.launch_power_dbm = float(self.launch_power_widget.value())
