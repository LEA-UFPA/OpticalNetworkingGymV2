"""Widget de cartão para representação de heurísticas de redes ópticas."""

from __future__ import annotations
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QVBoxLayout, QLabel, QCheckBox, QWidget
)
from optical_networking_gym_v2.gui.theme import COLORS, FONT_FAMILY


class HeuristicCard(QFrame):
    """Cartão visual para exibir e selecionar heurísticas de roteamento e alocação de espectro.
    
    Apresenta título, categoria, descrição, complexidade computacional e um checkbox.
    O estado do checkbox é alternado clicando-se em qualquer lugar do cartão.
    Aplica cores de destaque personalizadas com base na categoria ou metadados fornecidos.
    """

    toggled = Signal(bool)  # Emitido quando o estado de seleção do cartão muda

    def __init__(
        self,
        title: str,
        category: str,
        description: str,
        complexity: str,
        accent: str = "primary",
        checked: bool = False,
        parent: QWidget | None = None
    ) -> None:
        """Inicializa o cartão de heurística.

        Parameters
        ----------
        title : str
            Título da heurística (ex: 'Shortest Path').
        category : str
            Categoria da heurística (ex: 'Roteamento', 'Alocação').
        description : str
            Breve descrição do funcionamento do algoritmo.
        complexity : str
            Complexidade computacional (ex: 'O(V log V + E)').
        accent : str, optional
            Cor de destaque: 'primary', 'success', 'warning', 'accent', 'info' ou cor HEX.
        checked : bool, optional
            Estado inicial de seleção do cartão.
        parent : QWidget, optional
            Widget pai.
        """
        super().__init__(parent)
        self.title_text = title
        self.category_text = category
        self.description_text = description
        self.complexity_text = complexity
        self.accent = accent.lower()

        self.setObjectName("HeuristicCardFrame")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        # Layout horizontal principal do cartão
        self.main_layout = QHBoxLayout(self)
        self.main_layout.setContentsMargins(12, 12, 12, 12)
        self.main_layout.setSpacing(12)

        accent_color_hex = self._get_accent_hex()

        # 1. Barra de destaque vertical (Accent Bar) na lateral esquerda
        self.accent_bar = QFrame()
        self.accent_bar.setFixedWidth(4)
        self.accent_bar.setStyleSheet(f"""
            background-color: {accent_color_hex};
            border-radius: 2px;
        """)
        self.main_layout.addWidget(self.accent_bar)

        # 2. Painel central com as informações de texto
        self.text_container = QWidget()
        self.text_layout = QVBoxLayout(self.text_container)
        self.text_layout.setContentsMargins(0, 0, 0, 0)
        self.text_layout.setSpacing(6)

        # Linha superior: Título e Badge de Categoria
        self.header_layout = QHBoxLayout()
        self.header_layout.setContentsMargins(0, 0, 0, 0)
        self.header_layout.setSpacing(8)

        self.title_label = QLabel(title)
        self.title_label.setStyleSheet(f"""
            font-family: {FONT_FAMILY};
            font-size: 13px;
            font-weight: bold;
            color: {COLORS.text};
        """)
        self.header_layout.addWidget(self.title_label)

        self.category_badge = QLabel(category.upper())
        self.category_badge.setStyleSheet(f"""
            QLabel {{
                background-color: {COLORS.input_bg};
                color: {accent_color_hex};
                border: 1px solid {accent_color_hex}40;
                border-radius: 4px;
                padding: 2px 6px;
                font-family: {FONT_FAMILY};
                font-size: 9px;
                font-weight: 700;
            }}
        """)
        self.header_layout.addWidget(self.category_badge)
        self.header_layout.addStretch()
        self.text_layout.addLayout(self.header_layout)

        # Descrição detalhada (com quebra de linha ativada)
        self.desc_label = QLabel(description)
        self.desc_label.setWordWrap(True)
        self.desc_label.setStyleSheet(f"""
            font-family: {FONT_FAMILY};
            font-size: 11px;
            color: {COLORS.text_secondary};
            line-height: 14px;
        """)
        self.text_layout.addWidget(self.desc_label)

        # Rótulo de Complexidade no rodapé
        self.complexity_label = QLabel(f"Complexidade: {complexity}")
        self.complexity_label.setStyleSheet(f"""
            font-family: {FONT_FAMILY};
            font-size: 10px;
            font-weight: 600;
            color: {COLORS.text_disabled};
        """)
        self.text_layout.addWidget(self.complexity_label)

        self.main_layout.addWidget(self.text_container, 1)

        # 3. Checkbox na lateral direita para indicar seleção
        self.checkbox = QCheckBox()
        self.checkbox.setChecked(checked)
        self.checkbox.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.checkbox.toggled.connect(self._on_checkbox_toggled)
        self.main_layout.addWidget(self.checkbox)

        # Inicializa a folha de estilo do cartão
        self.update_card_style()

    def _get_accent_hex(self) -> str:
        """Mapeia o nome do destaque para o código hexadecimal correspondente."""
        if self.accent == "success":
            return COLORS.success
        elif self.accent == "warning":
            return COLORS.warning
        elif self.accent == "accent":
            return COLORS.accent
        elif self.accent == "info":
            return COLORS.info
        elif self.accent == "primary":
            return COLORS.primary_light
        else:
            # Assume que seja uma cor HEX informada diretamente
            return self.accent

    def update_card_style(self) -> None:
        """Atualiza a folha de estilo dinamicamente com base na seleção e hover."""
        accent_color = self._get_accent_hex()
        is_checked = self.checkbox.isChecked()

        if is_checked:
            # Estilo quando o cartão está selecionado (borda com cor de destaque forte)
            self.setStyleSheet(f"""
                QFrame#HeuristicCardFrame {{
                    background-color: {COLORS.surface_light};
                    border: 2px solid {accent_color};
                    border-radius: 8px;
                }}
            """)
        else:
            # Estilo padrão (não selecionado) com efeito hover dinâmico
            self.setStyleSheet(f"""
                QFrame#HeuristicCardFrame {{
                    background-color: {COLORS.surface};
                    border: 1px solid {COLORS.border};
                    border-radius: 8px;
                }}
                QFrame#HeuristicCardFrame:hover {{
                    background-color: {COLORS.surface_hover};
                    border-color: {accent_color};
                }}
            """)

    def _on_checkbox_toggled(self, checked: bool) -> None:
        """Slot disparado quando o checkbox muda de estado."""
        self.update_card_style()
        self.toggled.emit(checked)

    def mousePressEvent(self, event) -> None:
        """Intercepta o clique no cartão para alternar a seleção."""
        # Se o usuário clicar em qualquer área do cartão (exceto no próprio checkbox que consome o clique),
        # o checkbox tem seu estado invertido.
        self.checkbox.setChecked(not self.checkbox.isChecked())
        super().mousePressEvent(event)

    def isChecked(self) -> bool:
        """Verifica se o cartão está selecionado.

        Returns
        -------
        bool
            True se estiver selecionado, False caso contrário.
        """
        return self.checkbox.isChecked()

    def setChecked(self, checked: bool) -> None:
        """Define o estado de seleção do cartão.

        Parameters
        ----------
        checked : bool
            True para selecionar, False para desmarcar.
        """
        self.checkbox.setChecked(checked)
