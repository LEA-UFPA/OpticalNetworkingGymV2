"""Widget de parâmetro com botão de ajuda integrado para simulação de redes ópticas."""

from __future__ import annotations
from typing import Union, Optional
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QLabel, QLineEdit, QSpinBox, QDoubleSpinBox,
    QSlider, QPushButton, QDialog, QVBoxLayout, QTextBrowser
)
from optical_networking_gym_v2.gui.theme import COLORS, FONT_FAMILY


class ParameterHelpDialog(QDialog):
    """Diálogo de ajuda educacional para os parâmetros da simulação.
    
    Exibe explicações detalhadas sobre o parâmetro, incluindo como ele afeta
    a simulação, valores típicos e fórmulas associadas.
    """

    def __init__(self, title: str, help_text: str, parent: QWidget | None = None) -> None:
        """Inicializa o diálogo de ajuda.

        Parameters
        ----------
        title : str
            Título do parâmetro.
        help_text : str
            Texto informativo detalhado em formato HTML.
        parent : QWidget, optional
            Widget pai do diálogo.
        """
        super().__init__(parent)
        self.setWindowTitle(f"Ajuda: {title}")
        self.setMinimumSize(450, 320)
        self.resize(500, 380)
        
        # Aplicar estilo escuro personalizado para o diálogo
        self.setStyleSheet(f"""
            QDialog {{
                background-color: {COLORS.surface};
                border: 2px solid {COLORS.border_light};
                border-radius: 8px;
            }}
            QLabel {{
                color: {COLORS.text};
                font-family: {FONT_FAMILY};
            }}
            QTextBrowser {{
                background-color: {COLORS.input_bg};
                color: {COLORS.text};
                border: 1px solid {COLORS.border};
                border-radius: 6px;
                padding: 10px;
                font-family: {FONT_FAMILY};
                font-size: 12px;
            }}
            QPushButton {{
                background-color: {COLORS.primary};
                color: {COLORS.text};
                border: 1px solid {COLORS.border_light};
                border-radius: 4px;
                padding: 6px 16px;
                font-weight: bold;
                font-family: {FONT_FAMILY};
            }}
            QPushButton:hover {{
                background-color: {COLORS.primary_light};
                border-color: {COLORS.accent};
            }}
            QPushButton:pressed {{
                background-color: {COLORS.primary_dark};
            }}
        """)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        
        # Título do Parâmetro
        self.title_label = QLabel(title)
        self.title_label.setStyleSheet(f"font-size: 16px; font-weight: 700; color: {COLORS.accent};")
        layout.addWidget(self.title_label)
        
        # Corpo de texto explicativo (suporta HTML formatado)
        self.text_browser = QTextBrowser()
        self.text_browser.setHtml(help_text)
        self.text_browser.setOpenExternalLinks(True)
        layout.addWidget(self.text_browser)
        
        # Botão Fechar
        self.close_button = QPushButton("Fechar")
        self.close_button.clicked.connect(self.accept)
        layout.addWidget(self.close_button, alignment=Qt.AlignmentFlag.AlignRight)


class ParameterWidget(QWidget):
    """Widget reutilizável contendo rótulo, entrada de dados e ajuda contextual.
    
    Suporta QLineEdit, QSpinBox, QDoubleSpinBox e QSlider como entradas,
    e inclui um botão de ajuda educacional explicativo.
    """
    
    valueChanged = Signal(object)  # Emitido quando o valor da entrada é modificado

    def __init__(
        self,
        label_text: str,
        input_type: str = "spinbox",
        default_value: Union[int, float, str] = 0,
        min_value: Optional[Union[int, float]] = None,
        max_value: Optional[Union[int, float]] = None,
        step: Optional[Union[int, float]] = None,
        help_title: str = "",
        help_text: str = "",
        parent: QWidget | None = None
    ) -> None:
        """Inicializa o widget de parâmetro.

        Parameters
        ----------
        label_text : str
            Texto a ser exibido no rótulo.
        input_type : str, optional
            Tipo de entrada: 'lineedit', 'spinbox', 'doublespinbox' ou 'slider'.
        default_value : Union[int, float, str], optional
            Valor padrão inicial da entrada.
        min_value : Union[int, float], optional
            Valor mínimo permitido para a entrada (se aplicável).
        max_value : Union[int, float], optional
            Valor máximo permitido para a entrada (se aplicável).
        step : Union[int, float], optional
            Intervalo de incremento para a entrada (se aplicável).
        help_title : str, optional
            Título da ajuda (padrão é o label_text).
        help_text : str, optional
            Texto explicativo HTML sobre o parâmetro.
        parent : QWidget, optional
            Widget pai.
        """
        super().__init__(parent)
        self.help_title = help_title or label_text
        self.help_text = help_text or "Nenhuma explicação educacional disponível para este parâmetro."
        self.input_type = input_type.lower()
        
        # Configurar layout horizontal
        self.main_layout = QHBoxLayout(self)
        self.main_layout.setContentsMargins(0, 4, 0, 4)
        self.main_layout.setSpacing(8)
        
        # Rótulo (Label) do parâmetro
        self.label = QLabel(label_text)
        self.label.setMinimumWidth(150)
        self.label.setStyleSheet(f"font-family: {FONT_FAMILY}; font-size: 11px;")
        self.main_layout.addWidget(self.label)
        
        # Criação dinâmica e configuração do widget de entrada
        self.input_widget: QWidget
        
        if self.input_type == "lineedit":
            self.input_widget = QLineEdit()
            self.input_widget.setText(str(default_value))
            self.input_widget.textChanged.connect(self.valueChanged.emit)
            self.main_layout.addWidget(self.input_widget)
            
        elif self.input_type == "spinbox":
            spin = QSpinBox()
            spin.setMinimum(int(min_value) if min_value is not None else -999999)
            spin.setMaximum(int(max_value) if max_value is not None else 999999)
            if step is not None:
                spin.setSingleStep(int(step))
            spin.setValue(int(default_value))
            spin.valueChanged.connect(self.valueChanged.emit)
            self.input_widget = spin
            self.main_layout.addWidget(self.input_widget)
            
        elif self.input_type == "doublespinbox":
            dspin = QDoubleSpinBox()
            dspin.setMinimum(float(min_value) if min_value is not None else -999999.0)
            dspin.setMaximum(float(max_value) if max_value is not None else 999999.0)
            if step is not None:
                dspin.setSingleStep(float(step))
            dspin.setValue(float(default_value))
            dspin.valueChanged.connect(self.valueChanged.emit)
            self.input_widget = dspin
            self.main_layout.addWidget(self.input_widget)
            
        elif self.input_type == "slider":
            slider_container = QWidget()
            slider_layout = QHBoxLayout(slider_container)
            slider_layout.setContentsMargins(0, 0, 0, 0)
            slider_layout.setSpacing(8)
            
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setMinimum(int(min_value) if min_value is not None else 0)
            slider.setMaximum(int(max_value) if max_value is not None else 100)
            if step is not None:
                slider.setSingleStep(int(step))
            slider.setValue(int(default_value))
            
            # Label de feedback para o valor numérico do slider
            self.value_label = QLabel(str(default_value))
            self.value_label.setMinimumWidth(40)
            self.value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.value_label.setStyleSheet(f"color: {COLORS.text_secondary}; font-weight: bold;")
            
            def on_slider_changed(val: int) -> None:
                self.value_label.setText(str(val))
                self.valueChanged.emit(val)
                
            slider.valueChanged.connect(on_slider_changed)
            
            slider_layout.addWidget(slider, 1)
            slider_layout.addWidget(self.value_label)
            
            self.input_widget = slider
            self._slider_container = slider_container
            self.main_layout.addWidget(slider_container)
            
        else:
            raise ValueError(f"Tipo de entrada inválido: {self.input_type}")
            
        # Botão de ajuda [?] com estilo personalizado
        self.help_button = QPushButton("?")
        self.help_button.setToolTip("Ver explicação teórica sobre este parâmetro")
        self.help_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.help_button.setStyleSheet(f"""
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
        self.help_button.clicked.connect(self.show_help)
        self.main_layout.addWidget(self.help_button)
        
    def show_help(self) -> None:
        """Abre o diálogo explicativo sobre o parâmetro."""
        dialog = ParameterHelpDialog(self.help_title, self.help_text, self)
        dialog.exec()
        
    def value(self) -> Union[int, float, str]:
        """Retorna o valor atual do parâmetro.

        Returns
        -------
        Union[int, float, str]
            O valor da entrada de dados correspondente.
        """
        if self.input_type == "lineedit":
            return self.input_widget.text()
        elif self.input_type in ["spinbox", "doublespinbox", "slider"]:
            return self.input_widget.value()
        return ""
        
    def setValue(self, val: Union[int, float, str]) -> None:
        """Define o valor da entrada de dados.

        Parameters
        ----------
        val : Union[int, float, str]
            Novo valor.
        """
        if self.input_type == "lineedit":
            self.input_widget.setText(str(val))
        elif self.input_type == "spinbox":
            self.input_widget.setValue(int(val))
        elif self.input_type == "doublespinbox":
            self.input_widget.setValue(float(val))
        elif self.input_type == "slider":
            self.input_widget.setValue(int(val))
