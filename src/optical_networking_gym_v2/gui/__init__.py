"""
Optical Networking Gym — Interface Gráfica Profissional.

Módulo GUI baseado em PySide6 para configuração, execução e
visualização de simulações de redes ópticas.

Uso:
    python -m optical_networking_gym_v2.gui
    
Ou programaticamente:
    from optical_networking_gym_v2.gui import launch_gui
    launch_gui()
"""

from __future__ import annotations


def launch_gui(argv: list[str] | None = None) -> int:
    """Inicia a interface gráfica do simulador.

    Parameters
    ----------
    argv : list[str] | None
        Argumentos de linha de comando. Se None, usa sys.argv.

    Returns
    -------
    int
        Código de saída da aplicação.
    """
    import sys

    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QFont

    from .app import MainWindow
    from .theme import apply_theme

    if argv is None:
        argv = sys.argv

    # Habilitar High DPI scaling
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(argv)
    app.setApplicationName("Optical Networking Gym")
    app.setOrganizationName("UFPA")
    app.setApplicationVersion("2.0.0")

    # Aplicar tema claro profissional por padrão
    apply_theme(app, theme="light")

    # Fonte padrão
    font = QFont("Inter", 10)
    font.setHintingPreference(QFont.HintingPreference.PreferFullHinting)
    app.setFont(font)

    window = MainWindow()
    window.show()

    return app.exec()
