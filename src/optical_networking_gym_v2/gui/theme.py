"""
Tema profissional para a GUI do Optical Networking Gym.

Paleta de cores com suporte a tema claro e escuro,
animações suaves e efeitos hover.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QPalette, QColor, QFont
from PySide6.QtCore import Qt


# ── Paleta de cores ──────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class DarkColors:
    """Cores do tema escuro profissional."""

    background: str = "#1a1a2e"
    surface: str = "#16213e"
    surface_light: str = "#1f2b47"
    surface_hover: str = "#253552"
    primary: str = "#0f3460"
    primary_light: str = "#1a4a7a"
    primary_dark: str = "#0a2440"
    accent: str = "#e94560"
    accent_light: str = "#ff6b81"
    accent_dark: str = "#c0324a"
    success: str = "#00b894"
    success_light: str = "#00d4aa"
    warning: str = "#fdcb6e"
    warning_dark: str = "#e0a800"
    error: str = "#e74c3c"
    info: str = "#74b9ff"
    text: str = "#eaeaea"
    text_secondary: str = "#a0a0b0"
    text_disabled: str = "#5a5a6a"
    border: str = "#2a2a4a"
    border_light: str = "#3a3a5a"
    input_bg: str = "#0d1525"
    scrollbar: str = "#3a3a5a"
    scrollbar_hover: str = "#4a4a6a"
    shadow: str = "rgba(0, 0, 0, 0.3)"
    overlay: str = "rgba(26, 26, 46, 0.9)"


@dataclass(frozen=True, slots=True)
class LightColors:
    """Cores do tema claro profissional de alto contraste."""

    background: str = "#f8fafc"
    surface: str = "#ffffff"
    surface_light: str = "#f1f5f9"
    surface_hover: str = "#e2e8f0"
    primary: str = "#1e40af"
    primary_light: str = "#2563eb"
    primary_dark: str = "#1e3a8a"
    accent: str = "#dc2626"
    accent_light: str = "#ef4444"
    accent_dark: str = "#b91c1c"
    success: str = "#15803d"
    success_light: str = "#16a34a"
    warning: str = "#b45309"
    warning_dark: str = "#92400e"
    error: str = "#dc2626"
    info: str = "#1d4ed8"
    text: str = "#0f172a"
    text_secondary: str = "#334155"
    text_disabled: str = "#94a3b8"
    border: str = "#cbd5e1"
    border_light: str = "#e2e8f0"
    input_bg: str = "#ffffff"
    scrollbar: str = "#cbd5e1"
    scrollbar_hover: str = "#94a3b8"
    shadow: str = "rgba(0, 0, 0, 0.08)"
    overlay: str = "rgba(255, 255, 255, 0.95)"


# ── Estado global do tema ────────────────────────────────────────

CURRENT_THEME: str = "light"
COLORS: DarkColors | LightColors = LightColors()

# ── Fontes ───────────────────────────────────────────────────────

FONT_FAMILY = "'Inter', 'Segoe UI', 'Roboto', 'Helvetica Neue', sans-serif"
FONT_SIZE_XS = 9
FONT_SIZE_SM = 10
FONT_SIZE_MD = 11
FONT_SIZE_LG = 13
FONT_SIZE_XL = 16
FONT_SIZE_XXL = 20
FONT_SIZE_TITLE = 24

# ── Dimensões ────────────────────────────────────────────────────

BORDER_RADIUS = 8
BORDER_RADIUS_SM = 4
BORDER_RADIUS_LG = 12
PADDING_XS = 4
PADDING_SM = 8
PADDING_MD = 12
PADDING_LG = 16
PADDING_XL = 24
SIDEBAR_WIDTH = 220
ICON_SIZE = 20


def _build_stylesheet(colors: DarkColors | LightColors) -> str:
    """Gera o QSS (Qt Style Sheet) completo para o tema selecionado.

    Parameters
    ----------
    colors : DarkColors | LightColors
        Instância de cores do tema a ser aplicado.
    """

    return f"""
    /* ── Base ──────────────────────────────────────────── */

    QMainWindow, QWidget {{
        background-color: {colors.background};
        color: {colors.text};
        font-family: {FONT_FAMILY};
        font-size: {FONT_SIZE_MD}px;
    }}

    /* ── QLabel ────────────────────────────────────────── */

    QLabel {{
        color: {colors.text};
        background: transparent;
        padding: 0px;
    }}

    QLabel[class="heading"] {{
        font-size: {FONT_SIZE_XL}px;
        font-weight: 700;
        color: {colors.text};
    }}

    QLabel[class="subheading"] {{
        font-size: {FONT_SIZE_LG}px;
        font-weight: 600;
        color: {colors.text_secondary};
    }}

    QLabel[class="caption"] {{
        font-size: {FONT_SIZE_XS}px;
        color: {colors.text_secondary};
    }}

    QLabel[class="accent"] {{
        color: {colors.accent};
        font-weight: 600;
    }}

    /* ── QPushButton ───────────────────────────────────── */

    QPushButton {{
        background-color: {colors.surface};
        color: {colors.text};
        border: 1px solid {colors.border};
        border-radius: {BORDER_RADIUS}px;
        padding: {PADDING_SM}px {PADDING_LG}px;
        font-size: {FONT_SIZE_MD}px;
        font-weight: 600;
        min-height: 32px;
    }}

    QPushButton:hover {{
        background-color: {colors.surface_hover};
        border-color: {colors.primary};
        color: {colors.primary};
    }}

    QPushButton:pressed {{
        background-color: {colors.border};
    }}

    QPushButton:disabled {{
        background-color: {colors.surface_light};
        color: {colors.text_disabled};
        border: 1px solid {colors.border_light};
    }}

    QPushButton[class="primary"], QPushButton[class="dark"] {{
        background-color: #0f172a;
        border: 1px solid #000000;
        color: #ffffff;
        font-weight: 700;
    }}

    QPushButton[class="primary"]:hover, QPushButton[class="dark"]:hover {{
        background-color: #1e293b;
        border-color: #0f172a;
        color: #ffffff;
    }}

    QPushButton[class="primary"]:pressed, QPushButton[class="dark"]:pressed {{
        background-color: #000000;
    }}

    QPushButton[class="primary"]:disabled, QPushButton[class="dark"]:disabled {{
        background-color: {colors.surface_light};
        color: {colors.text_disabled};
        border: 1px solid {colors.border_light};
    }}

    QPushButton[class="accent"] {{
        background-color: {colors.accent};
        border: 1px solid {colors.accent_dark};
        color: #ffffff;
    }}

    QPushButton[class="accent"]:hover {{
        background-color: {colors.accent_light};
        color: #ffffff;
    }}

    QPushButton[class="accent"]:pressed {{
        background-color: {colors.accent_dark};
    }}

    QPushButton[class="accent"]:disabled {{
        background-color: {colors.surface_light};
        color: {colors.text_disabled};
        border: 1px solid {colors.border_light};
    }}

    QPushButton[class="success"] {{
        background-color: {colors.success};
        border: 1px solid {colors.success};
        color: #ffffff;
    }}

    QPushButton[class="success"]:hover {{
        background-color: {colors.success_light};
        color: #ffffff;
    }}

    QPushButton[class="success"]:disabled {{
        background-color: {colors.surface_light};
        color: {colors.text_disabled};
        border: 1px solid {colors.border_light};
    }}

    QPushButton[class="danger"] {{
        background-color: {colors.surface};
        border: 1px solid {colors.error};
        color: {colors.error};
    }}

    QPushButton[class="danger"]:hover {{
        background-color: {colors.error};
        color: #ffffff;
    }}

    QPushButton[class="danger"]:disabled {{
        background-color: {colors.surface_light};
        color: {colors.text_disabled};
        border: 1px solid {colors.border_light};
    }}

    QPushButton[class="flat"] {{
        background: transparent;
        border: none;
        color: {colors.text};
        padding: {PADDING_XS}px {PADDING_SM}px;
    }}

    QPushButton[class="flat"]:hover {{
        background-color: {colors.surface_hover};
    }}

    /* ── QLineEdit / QSpinBox / QDoubleSpinBox ─────────── */

    QLineEdit, QSpinBox, QDoubleSpinBox {{
        background-color: {colors.input_bg};
        color: {colors.text};
        border: 1px solid {colors.border};
        border-radius: {BORDER_RADIUS_SM}px;
        padding: {PADDING_SM}px {PADDING_MD}px;
        font-size: {FONT_SIZE_MD}px;
        min-height: 28px;
        selection-background-color: {colors.primary};
    }}

    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border-color: {colors.accent};
    }}

    QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
        background-color: {colors.surface};
        color: {colors.text_disabled};
    }}

    QSpinBox::up-button, QDoubleSpinBox::up-button {{
        subcontrol-origin: border;
        subcontrol-position: top right;
        width: 20px;
        border-left: 1px solid {colors.border};
        border-bottom: 1px solid {colors.border};
        border-top-right-radius: {BORDER_RADIUS_SM}px;
        background-color: {colors.surface_light};
    }}

    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover {{
        background-color: {colors.surface_hover};
    }}

    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        subcontrol-origin: border;
        subcontrol-position: bottom right;
        width: 20px;
        border-left: 1px solid {colors.border};
        border-bottom-right-radius: {BORDER_RADIUS_SM}px;
        background-color: {colors.surface_light};
    }}

    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
        background-color: {colors.surface_hover};
    }}

    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
        width: 0px;
        height: 0px;
        border-left: 4px solid transparent;
        border-right: 4px solid transparent;
        border-bottom: 5px solid {colors.text};
    }}

    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
        width: 0px;
        height: 0px;
        border-left: 4px solid transparent;
        border-right: 4px solid transparent;
        border-top: 5px solid {colors.text};
    }}

    /* ── QComboBox ──────────────────────────────────────── */

    QComboBox {{
        background-color: {colors.input_bg};
        color: {colors.text};
        border: 1px solid {colors.border};
        border-radius: {BORDER_RADIUS_SM}px;
        padding: {PADDING_SM}px {PADDING_MD}px;
        font-size: {FONT_SIZE_MD}px;
        min-height: 28px;
    }}

    QComboBox:hover {{
        border-color: {colors.accent};
    }}

    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 24px;
        border-left: 1px solid {colors.border};
        border-top-right-radius: {BORDER_RADIUS_SM}px;
        border-bottom-right-radius: {BORDER_RADIUS_SM}px;
        background-color: {colors.surface_light};
    }}

    QComboBox::down-arrow {{
        width: 0px;
        height: 0px;
        border-left: 5px solid transparent;
        border-right: 5px solid transparent;
        border-top: 6px solid {colors.text};
    }}

    QComboBox QAbstractItemView {{
        background-color: {colors.surface};
        color: {colors.text};
        border: 1px solid {colors.border_light};
        border-radius: {BORDER_RADIUS_SM}px;
        selection-background-color: {colors.primary};
        selection-color: #ffffff;
        padding: {PADDING_XS}px;
    }}

    /* ── QCheckBox / QRadioButton ──────────────────────── */

    QCheckBox, QRadioButton {{
        color: {colors.text};
        spacing: {PADDING_SM}px;
        font-size: {FONT_SIZE_MD}px;
    }}

    QCheckBox::indicator {{
        width: 18px;
        height: 18px;
        border: 2px solid {colors.border_light};
        border-radius: {BORDER_RADIUS_SM}px;
        background-color: {colors.input_bg};
    }}

    QCheckBox::indicator:checked {{
        background-color: {colors.accent};
        border-color: {colors.accent};
    }}

    QCheckBox::indicator:hover {{
        border-color: {colors.accent};
    }}

    QRadioButton::indicator {{
        width: 18px;
        height: 18px;
        border: 2px solid {colors.border_light};
        border-radius: 9px;
        background-color: {colors.input_bg};
    }}

    QRadioButton::indicator:checked {{
        background-color: {colors.accent};
        border-color: {colors.accent};
    }}

    /* ── QSlider ───────────────────────────────────────── */

    QSlider::groove:horizontal {{
        border: none;
        height: 6px;
        background-color: {colors.surface_light};
        border-radius: 3px;
    }}

    QSlider::handle:horizontal {{
        background-color: {colors.accent};
        border: 2px solid {colors.accent_dark};
        width: 16px;
        height: 16px;
        margin: -6px 0;
        border-radius: 9px;
    }}

    QSlider::handle:horizontal:hover {{
        background-color: {colors.accent_light};
        border-color: {colors.accent};
    }}

    QSlider::sub-page:horizontal {{
        background-color: {colors.accent};
        border-radius: 3px;
    }}

    /* ── QProgressBar ──────────────────────────────────── */

    QProgressBar {{
        border: 1px solid {colors.border};
        border-radius: {BORDER_RADIUS}px;
        background-color: {colors.surface};
        text-align: center;
        color: {colors.text};
        font-size: {FONT_SIZE_SM}px;
        font-weight: 600;
        min-height: 22px;
    }}

    QProgressBar::chunk {{
        background: qlineargradient(
            x1:0, y1:0, x2:1, y2:0,
            stop:0 {colors.accent_dark},
            stop:1 {colors.accent}
        );
        border-radius: {BORDER_RADIUS}px;
    }}

    /* ── QTabWidget / QTabBar ──────────────────────────── */

    QTabWidget::pane {{
        border: 1px solid {colors.border};
        border-radius: {BORDER_RADIUS}px;
        background-color: {colors.background};
        top: -1px;
    }}

    QTabBar::tab {{
        background-color: {colors.surface};
        color: {colors.text_secondary};
        border: 1px solid {colors.border};
        border-bottom: none;
        padding: {PADDING_SM}px {PADDING_LG}px;
        margin-right: 2px;
        border-top-left-radius: {BORDER_RADIUS}px;
        border-top-right-radius: {BORDER_RADIUS}px;
        font-weight: 500;
    }}

    QTabBar::tab:selected {{
        background-color: {colors.background};
        color: {colors.accent};
        border-bottom: 2px solid {colors.accent};
        font-weight: 700;
    }}

    QTabBar::tab:hover:!selected {{
        background-color: {colors.surface_hover};
        color: {colors.text};
    }}

    /* ── QGroupBox ─────────────────────────────────────── */

    QGroupBox {{
        font-size: {FONT_SIZE_LG}px;
        font-weight: 700;
        color: {colors.text};
        border: 1px solid {colors.border};
        border-radius: {BORDER_RADIUS}px;
        margin-top: 12px;
        padding-top: 20px;
        background-color: {colors.surface};
    }}

    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        padding: 4px 12px;
        background-color: {colors.primary};
        border-radius: {BORDER_RADIUS_SM}px;
        color: #ffffff;
    }}

    /* ── QScrollArea / QScrollBar ──────────────────────── */

    QScrollArea {{
        border: none;
        background: transparent;
    }}

    QScrollBar:vertical {{
        background-color: transparent;
        width: 10px;
        margin: 0;
    }}

    QScrollBar::handle:vertical {{
        background-color: {colors.scrollbar};
        border-radius: 5px;
        min-height: 30px;
    }}

    QScrollBar::handle:vertical:hover {{
        background-color: {colors.scrollbar_hover};
    }}

    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}

    QScrollBar:horizontal {{
        background-color: transparent;
        height: 10px;
        margin: 0;
    }}

    QScrollBar::handle:horizontal {{
        background-color: {colors.scrollbar};
        border-radius: 5px;
        min-width: 30px;
    }}

    QScrollBar::handle:horizontal:hover {{
        background-color: {colors.scrollbar_hover};
    }}

    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0px;
    }}

    /* ── QTextEdit / QPlainTextEdit ────────────────────── */

    QTextEdit, QPlainTextEdit {{
        background-color: {colors.input_bg};
        color: {colors.text};
        border: 1px solid {colors.border};
        border-radius: {BORDER_RADIUS_SM}px;
        padding: {PADDING_SM}px;
        font-family: 'JetBrains Mono', 'Consolas', 'Courier New', monospace;
        font-size: {FONT_SIZE_SM}px;
        selection-background-color: {colors.primary};
    }}

    /* ── QTableView / QHeaderView ──────────────────────── */

    QTableView {{
        background-color: {colors.surface};
        color: {colors.text};
        border: 1px solid {colors.border};
        border-radius: {BORDER_RADIUS_SM}px;
        gridline-color: {colors.border};
        selection-background-color: {colors.primary};
        alternate-background-color: {colors.surface_light};
    }}

    QHeaderView::section {{
        background-color: {colors.primary_dark};
        color: #ffffff;
        padding: {PADDING_SM}px;
        border: none;
        border-right: 1px solid {colors.border};
        border-bottom: 1px solid {colors.border};
        font-weight: 700;
        font-size: {FONT_SIZE_SM}px;
    }}

    /* ── QToolTip ───────────────────────────────────────── */

    QToolTip {{
        background-color: {colors.surface};
        color: {colors.text};
        border: 1px solid {colors.accent};
        border-radius: {BORDER_RADIUS_SM}px;
        padding: {PADDING_SM}px {PADDING_MD}px;
        font-size: {FONT_SIZE_SM}px;
    }}

    /* ── QSplitter ─────────────────────────────────────── */

    QSplitter::handle {{
        background-color: {colors.border};
    }}

    QSplitter::handle:horizontal {{
        width: 2px;
    }}

    QSplitter::handle:vertical {{
        height: 2px;
    }}

    /* ── QStatusBar ────────────────────────────────────── */

    QStatusBar {{
        background-color: {colors.surface};
        color: {colors.text_secondary};
        border-top: 1px solid {colors.border};
        font-size: {FONT_SIZE_SM}px;
        padding: 2px {PADDING_SM}px;
    }}

    QStatusBar QLabel {{
        padding: 0 {PADDING_SM}px;
    }}

    /* ── QMenuBar / QMenu ──────────────────────────────── */

    QMenuBar {{
        background-color: {colors.surface};
        color: {colors.text};
        border-bottom: 1px solid {colors.border};
        padding: 2px;
    }}

    QMenuBar::item {{
        padding: {PADDING_SM}px {PADDING_MD}px;
        border-radius: {BORDER_RADIUS_SM}px;
    }}

    QMenuBar::item:selected {{
        background-color: {colors.surface_hover};
    }}

    QMenu {{
        background-color: {colors.surface};
        color: {colors.text};
        border: 1px solid {colors.border_light};
        border-radius: {BORDER_RADIUS}px;
        padding: {PADDING_XS}px;
    }}

    QMenu::item {{
        padding: {PADDING_SM}px {PADDING_LG}px;
        border-radius: {BORDER_RADIUS_SM}px;
    }}

    QMenu::item:selected {{
        background-color: {colors.primary};
        color: #ffffff;
    }}

    QMenu::separator {{
        height: 1px;
        background-color: {colors.border};
        margin: {PADDING_XS}px {PADDING_SM}px;
    }}

    /* ── Sidebar Navigation ────────────────────────────── */

    QListWidget {{
        background-color: {colors.surface};
        border: none;
        border-right: 1px solid {colors.border};
        outline: none;
        font-size: {FONT_SIZE_MD}px;
    }}

    QListWidget::item {{
        color: {colors.text_secondary};
        padding: {PADDING_MD}px {PADDING_LG}px;
        border-radius: 0px;
        border-left: 3px solid transparent;
    }}

    QListWidget::item:selected {{
        background-color: {colors.primary};
        color: #ffffff;
        border-left: 4px solid {colors.accent};
        font-weight: 700;
    }}

    QListWidget::item:hover:!selected {{
        background-color: {colors.surface_hover};
        color: {colors.text};
    }}

    /* ── Card Frame ────────────────────────────────────── */

    QFrame[class="card"] {{
        background-color: {colors.surface};
        border: 1px solid {colors.border};
        border-radius: {BORDER_RADIUS}px;
        padding: {PADDING_LG}px;
    }}

    QFrame[class="card"]:hover {{
        border-color: {colors.accent};
    }}

    QFrame[class="card-selected"] {{
        background-color: {colors.surface};
        border: 2px solid {colors.accent};
        border-radius: {BORDER_RADIUS}px;
        padding: {PADDING_LG}px;
    }}

    QFrame[class="surface"] {{
        background-color: {colors.surface};
        border: 1px solid {colors.border};
        border-radius: {BORDER_RADIUS}px;
    }}

    /* ── Separator ─────────────────────────────────────── */

    QFrame[class="separator"] {{
        background-color: {colors.border};
        max-height: 1px;
        min-height: 1px;
    }}
    """


_STYLESHEET_CACHE: dict[str, str] = {}


def apply_theme(app: QApplication, theme: str = "light") -> None:
    """Aplica o tema selecionado à aplicação.

    Parameters
    ----------
    app : QApplication
        Instância da aplicação Qt.
    theme : str
        Nome do tema: ``'light'`` ou ``'dark'``.
    """
    global COLORS, CURRENT_THEME, _STYLESHEET_CACHE

    # Seleciona a paleta de cores adequada
    if theme == "dark":
        COLORS = DarkColors()
    else:
        COLORS = LightColors()

    CURRENT_THEME = theme

    # Paleta Qt
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(COLORS.background))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(COLORS.text))
    palette.setColor(QPalette.ColorRole.Base, QColor(COLORS.input_bg))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(COLORS.surface))
    palette.setColor(QPalette.ColorRole.Text, QColor(COLORS.text))
    palette.setColor(QPalette.ColorRole.Button, QColor(COLORS.primary))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(COLORS.text))
    palette.setColor(QPalette.ColorRole.BrightText, QColor(COLORS.accent))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(COLORS.accent))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(COLORS.surface))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(COLORS.text))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(COLORS.text_disabled))

    # Cores desabilitadas
    palette.setColor(
        QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text,
        QColor(COLORS.text_disabled),
    )
    palette.setColor(
        QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText,
        QColor(COLORS.text_disabled),
    )

    app.setPalette(palette)

    # Stylesheet (com cache por tema)
    if theme not in _STYLESHEET_CACHE:
        _STYLESHEET_CACHE[theme] = _build_stylesheet(COLORS)
    app.setStyleSheet(_STYLESHEET_CACHE[theme])


def clear_theme_cache() -> None:
    """Limpa o cache de stylesheets para forçar reconstrução."""
    global _STYLESHEET_CACHE
    _STYLESHEET_CACHE.clear()
