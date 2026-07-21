"""Widget de tela de plotagem (canvas) Matplotlib integrado à interface PySide6."""

from __future__ import annotations
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap
from PySide6.QtWidgets import QWidget
from optical_networking_gym_v2.gui.theme import COLORS


class PlotCanvas(FigureCanvas):
    """Widget de tela de plotagem Matplotlib integrado ao Qt/PySide6.
    
    Fornece métodos específicos para exibir gráficos de desempenho de redes
    ópticas, tais como Taxa de Bloqueio, Bloqueio de Taxa de Bits,
    Gráfico de Interrupções, Histograma de Modulações, Comparação de Heurísticas
    e Ocupação Espectral de Links.
    """

    def __init__(self, parent: QWidget | None = None, width: float = 5.0, height: float = 4.0, dpi: float = 100.0) -> None:
        """Inicializa o canvas de plotagem.

        Parameters
        ----------
        parent : QWidget, optional
            Widget pai da tela de plotagem.
        width : float, optional
            Largura da figura em polegadas.
        height : float, optional
            Altura da figura em polegadas.
        dpi : float, optional
            Resolução da figura (dots per inch).
        """
        # Inicializa a figura do Matplotlib com fundo igual ao do container da GUI (COLORS.surface)
        self.fig = Figure(figsize=(width, height), dpi=dpi, facecolor=COLORS.surface)
        super().__init__(self.fig)
        self.setParent(parent)

        # Adiciona um eixo inicial padrão
        self.ax = self.fig.add_subplot(111)
        self._apply_dark_theme(self.ax)

    def _apply_dark_theme(self, ax) -> None:
        """Aplica o tema visual profissional ao subplot do Matplotlib.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Os eixos a serem estilizados.
        """
        from optical_networking_gym_v2.gui.theme import COLORS

        # Atualiza cor de fundo da figura e da área de plotagem
        self.fig.patch.set_facecolor(COLORS.surface)
        ax.set_facecolor(COLORS.input_bg)

        # Configuração das bordas (spines)
        for spine in ax.spines.values():
            spine.set_color(COLORS.border)
            spine.set_linewidth(1.0)

        # Configuração dos ticks (marcas dos eixos) e rótulos
        ax.tick_params(colors=COLORS.text, labelsize=9)
        ax.xaxis.label.set_color(COLORS.text_secondary)
        ax.yaxis.label.set_color(COLORS.text_secondary)
        ax.title.set_color(COLORS.text)

        # Habilita grid personalizado estilo pontilhado
        ax.grid(True, color=COLORS.border, linestyle="--", linewidth=0.5)

    def clear_canvas(self) -> None:
        """Limpa a figura inteira e redefine o subplot padrão."""
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        self._apply_dark_theme(self.ax)
        self.draw()

    def plot_blocking_rate_vs_load(self, loads: list[float] | np.ndarray, blocking_rates: dict[str, list[float] | np.ndarray]) -> None:
        """Plota a Taxa de Bloqueio em função da Carga (Erlang) para múltiplos algoritmos/heurísticas.

        Parameters
        ----------
        loads : list[float] or np.ndarray
            Pontos de carga da simulação representados no eixo X.
        blocking_rates : dict[str, list[float] or np.ndarray]
            Dicionário associando o nome de cada heurística à lista correspondente de taxas de bloqueio.
        """
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        self._apply_dark_theme(self.ax)

        palette = [COLORS.accent, COLORS.info, COLORS.success, COLORS.warning]
        
        for i, (name, rates) in enumerate(blocking_rates.items()):
            color = palette[i % len(palette)]
            self.ax.plot(loads, rates, marker='o', markersize=5, linewidth=2, label=name, color=color)

        self.ax.set_title("Taxa de Bloqueio vs. Carga da Rede")
        self.ax.set_xlabel("Carga da Rede (Erlang)")
        self.ax.set_ylabel("Taxa de Bloqueio")

        # Escala logarítmica para o eixo Y se houver valores maiores que zero
        has_positives = any(any(r > 0 for r in rates) for rates in blocking_rates.values())
        if has_positives:
            self.ax.set_yscale("log")
        else:
            self.ax.set_yscale("linear")

        self.ax.legend(facecolor=COLORS.surface, edgecolor=COLORS.border, labelcolor=COLORS.text, fontsize=9)
        self.fig.tight_layout()
        self.draw()

    def plot_bit_rate_blocking_vs_load(self, loads: list[float] | np.ndarray, bit_rate_blocking: dict[str, list[float] | np.ndarray]) -> None:
        """Plota a Taxa de Bloqueio de Banda (Bit Rate Blocking) vs Carga.

        Parameters
        ----------
        loads : list[float] or np.ndarray
            Valores de carga (Erlang).
        bit_rate_blocking : dict[str, list[float] or np.ndarray]
            Dicionário mapeando a heurística para as taxas correspondentes de bloqueio de bits.
        """
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        self._apply_dark_theme(self.ax)

        palette = [COLORS.info, COLORS.accent, COLORS.warning, COLORS.success]

        for i, (name, rates) in enumerate(bit_rate_blocking.items()):
            color = palette[i % len(palette)]
            self.ax.plot(loads, rates, marker='s', markersize=5, linewidth=2, label=name, color=color)

        self.ax.set_title("Bloqueio de Taxa de Bits vs. Carga da Rede")
        self.ax.set_xlabel("Carga da Rede (Erlang)")
        self.ax.set_ylabel("Taxa de Bloqueio de Bits")

        has_positives = any(any(r > 0 for r in rates) for rates in bit_rate_blocking.values())
        if has_positives:
            self.ax.set_yscale("log")
        else:
            self.ax.set_yscale("linear")

        self.ax.legend(facecolor=COLORS.surface, edgecolor=COLORS.border, labelcolor=COLORS.text, fontsize=9)
        self.fig.tight_layout()
        self.draw()

    def plot_disruptions_vs_load(self, loads: list[float] | np.ndarray, disruptions: dict[str, list[float] | np.ndarray]) -> None:
        """Plota o número acumulado de interrupções de canais (disruptions) vs Carga.

        Parameters
        ----------
        loads : list[float] or np.ndarray
            Valores de carga da simulação (Erlang).
        disruptions : dict[str, list[float] or np.ndarray]
            Dicionário com a quantidade de interrupções por heurística ao longo das cargas.
        """
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        self._apply_dark_theme(self.ax)

        palette = [COLORS.warning, COLORS.accent, COLORS.success, COLORS.info]

        for i, (name, values) in enumerate(disruptions.items()):
            color = palette[i % len(palette)]
            self.ax.plot(loads, values, marker='^', markersize=5, linewidth=2, label=name, color=color)

        self.ax.set_title("Interrupções de Serviços vs. Carga da Rede")
        self.ax.set_xlabel("Carga da Rede (Erlang)")
        self.ax.set_ylabel("Quantidade de Interrupções")

        self.ax.legend(facecolor=COLORS.surface, edgecolor=COLORS.border, labelcolor=COLORS.text, fontsize=9)
        self.fig.tight_layout()
        self.draw()

    def plot_modulation_histogram(self, modulations: dict[str, dict[str, int]] | dict[str, int]) -> None:
        """Plota um histograma ou gráfico de barras da utilização de formatos de modulação pelas heurísticas.

        Parameters
        ----------
        modulations : dict[str, dict[str, int]] or dict[str, int]
            Se for dicionário simples {formato: contagem}, plota a distribuição geral.
            Se for aninhado {nome_heuristica: {formato: contagem}}, plota um gráfico agrupado para comparação.
        """
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        self._apply_dark_theme(self.ax)

        if not modulations:
            self.draw()
            return

        # Normaliza caso seja um dicionário simples de modulações sem separação por heurística
        raw_values = next(iter(modulations.values()))
        if not isinstance(raw_values, dict):
            normalized_data = {"Geral": modulations}
        else:
            normalized_data = modulations

        # Descobre os formatos de modulação presentes para definir o eixo X ordenado
        unique_formats = set()
        for fmt_dict in normalized_data.values():
            unique_formats.update(fmt_dict.keys())
        formats_list = sorted(list(unique_formats))

        x = np.arange(len(formats_list))
        num_heuristics = len(normalized_data)
        width = 0.7 / num_heuristics

        palette = [COLORS.accent, COLORS.info, COLORS.success, COLORS.warning]

        for i, (heur_name, fmt_counts) in enumerate(normalized_data.items()):
            counts = [fmt_counts.get(fmt, 0) for fmt in formats_list]
            # Calcula a posição correta de cada barra no grupo
            bar_pos = x - 0.35 + (i * width) + (width / 2.0)
            color = palette[i % len(palette)]
            self.ax.bar(bar_pos, counts, width, label=heur_name, color=color, edgecolor=COLORS.border)

        self.ax.set_title("Distribuição de Formatos de Modulação")
        self.ax.set_xlabel("Formatos de Modulação")
        self.ax.set_ylabel("Frequência de Uso")
        self.ax.set_xticks(x)
        self.ax.set_xticklabels(formats_list)

        self.ax.legend(facecolor=COLORS.surface, edgecolor=COLORS.border, labelcolor=COLORS.text, fontsize=9)
        self.fig.tight_layout()
        self.draw()

    def plot_heuristics_comparison(self, metrics: dict[str, float], metric_name: str = "Bloqueio Médio") -> None:
        """Plota um gráfico de barras comparativo entre as heurísticas sob uma determinada métrica.

        Parameters
        ----------
        metrics : dict[str, float]
            Associação {nome_da_heuristica: valor_da_metrica}.
        metric_name : str, optional
            Rótulo da métrica a ser exibido no eixo Y.
        """
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        self._apply_dark_theme(self.ax)

        if not metrics:
            self.draw()
            return

        heuristics = list(metrics.keys())
        values = list(metrics.values())

        palette = [COLORS.accent, COLORS.info, COLORS.success, COLORS.warning]
        bar_colors = [palette[i % len(palette)] for i in range(len(heuristics))]

        # Desenha as barras
        bars = self.ax.bar(heuristics, values, color=bar_colors, edgecolor=COLORS.border, width=0.4)

        # Insere anotações de valores numéricos por cima de cada barra
        for bar in bars:
            height = bar.get_height()
            # Formatação especial para números muito pequenos (ex: eixos científicos de bloqueio)
            text_val = f"{height:.2e}" if (0 < height < 0.01) else f"{height:.4f}"
            self.ax.annotate(
                text_val,
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),  # 3 pontos de offset vertical superior
                textcoords="offset points",
                ha="center", va="bottom",
                color=COLORS.text, fontsize=8, weight='bold'
            )

        self.ax.set_title(f"Comparação de Desempenho: {metric_name}")
        self.ax.set_xlabel("Heurísticas Avaliadas")
        self.ax.set_ylabel(metric_name)

        self.fig.tight_layout()
        self.draw()

    def plot_link_spectrum_occupancy(self, occupancy_matrix: list[list[int]] | np.ndarray, link_names: list[str] | None = None) -> None:
        """Exibe um mapa de calor (Heatmap) da ocupação de slots de espectro por link da rede.

        Parameters
        ----------
        occupancy_matrix : list[list[int]] or np.ndarray
            Matriz 2D bidimensional. Linhas representam links e colunas slots de espectro.
            Valor 0 indica canal livre, valor 1 indica canal ocupado.
        link_names : list[str], optional
            Lista contendo a identificação ou nome textual dos links da rede.
        """
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        
        # Desliga grid padrão para evitar sobreposição visual no heatmap
        self._apply_dark_theme(self.ax)
        self.ax.grid(False)

        matrix = np.array(occupancy_matrix)
        if matrix.size == 0:
            self.draw()
            return

        # Paleta de cores exclusiva para o espectro (Livre = surface_light, Ocupado = accent)
        spectrum_cmap = LinearSegmentedColormap.from_list(
            'spectrum_cmap',
            [COLORS.surface_light, COLORS.accent],
            N=2
        )

        # Plotagem da imagem da matriz usando interpolação mais próxima (bloco discreto)
        self.ax.imshow(matrix, aspect='auto', cmap=spectrum_cmap, interpolation='nearest')

        self.ax.set_title("Ocupação de Espectro nos Links da Rede")
        self.ax.set_xlabel("Índice dos Slots de Espectro")
        self.ax.set_ylabel("Links / Fibras Ópticas")

        num_links = matrix.shape[0]
        self.ax.set_yticks(np.arange(num_links))
        
        if link_names and len(link_names) == num_links:
            self.ax.set_yticklabels(link_names)
        else:
            self.ax.set_yticklabels([f"Link {i}" for i in range(num_links)])

        # Adiciona legenda para a interpretação de cores binárias
        legend_patches = [
            Patch(facecolor=COLORS.surface_light, edgecolor=COLORS.border, label='Livre'),
            Patch(facecolor=COLORS.accent, edgecolor=COLORS.border, label='Ocupado')
        ]
        self.ax.legend(
            handles=legend_patches, 
            loc='upper right', 
            facecolor=COLORS.surface, 
            edgecolor=COLORS.border, 
            labelcolor=COLORS.text,
            fontsize=8
        )

        self.fig.tight_layout()
        self.draw()
