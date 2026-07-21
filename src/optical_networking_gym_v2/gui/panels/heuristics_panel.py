"""Painel de Seleção de Heurísticas de Roteamento e Alocação de Espectro (RMSA).

Permite listar, pesquisar, filtrar e selecionar múltiplas heurísticas de
roteamento, modulação e alocação de espectro (RMLSA) para fins de comparação.
Inclui detalhes de complexidade e uma referência de estudo na barra lateral direita.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QComboBox,
    QGroupBox, QTextBrowser, QFrame, QSplitter, QScrollArea
)

from optical_networking_gym_v2.gui.theme import COLORS, FONT_FAMILY, FONT_SIZE_SM
from optical_networking_gym_v2.gui.models.gui_config import GUIState
from optical_networking_gym_v2.gui.models.run_config import HEURISTIC_CATALOG, HeuristicEntry
from optical_networking_gym_v2.gui.widgets.heuristic_card import HeuristicCard


class HeuristicsPanel(QWidget):
    """Painel da interface responsável por gerenciar a seleção e visualização de heurísticas.

    Utiliza o widget HeuristicCard para dispor as opções em formato de lista com rolagem,
    com suporte a filtros de pesquisa textual e por categoria de execução.
    """

    state_changed = Signal()  # Emitido quando a lista de heurísticas selecionadas muda

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        # Layout principal horizontal com divisor (Splitter)
        self.main_layout = QHBoxLayout(self)
        self.main_layout.setContentsMargins(12, 12, 12, 12)
        self.main_layout.setSpacing(16)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_layout.addWidget(splitter)

        # ── Coluna da Esquerda: Filtro e Lista de Heurísticas ─────────────
        self.list_container = QWidget()
        list_layout = QVBoxLayout(self.list_container)
        list_layout.setContentsMargins(0, 0, 0, 0)
        list_layout.setSpacing(12)

        # Barra de Filtros (Pesquisa + Categoria)
        self.filter_group = QGroupBox("Filtros de Busca")
        self.filter_group.setStyleSheet("QGroupBox { margin-top: 0px; padding-top: 14px; }")
        filter_layout = QHBoxLayout(self.filter_group)
        filter_layout.setContentsMargins(12, 12, 12, 12)
        filter_layout.setSpacing(10)

        # Campo de Busca Textual
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Buscar heurística por nome ou descrição...")
        self.search_input.textChanged.connect(self._apply_filters)
        filter_layout.addWidget(self.search_input, 2)

        # Combobox de Categoria
        self.category_combo = QComboBox()
        self.category_combo.addItems(["Todas as Categorias", "Apenas Runtime", "Apenas Masked"])
        self.category_combo.currentTextChanged.connect(self._apply_filters)
        filter_layout.addWidget(self.category_combo, 1)

        list_layout.addWidget(self.filter_group)

        # Área de Rolagem para os Cartões de Heurísticas
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setStyleSheet(f"""
            QScrollArea {{
                background-color: transparent;
            }}
        """)

        self.scroll_widget = QWidget()
        self.scroll_widget.setStyleSheet(f"background-color: transparent;")
        self.cards_layout = QVBoxLayout(self.scroll_widget)
        self.cards_layout.setContentsMargins(0, 0, 8, 0)
        self.cards_layout.setSpacing(10)

        # Instanciação dos cartões com base no HEURISTIC_CATALOG
        self.cards: dict[str, HeuristicCard] = {}
        for entry in HEURISTIC_CATALOG:
            # Mapeamento do nível de complexidade para cores do tema
            accent_color = "primary"
            if entry.complexity == "low":
                accent_color = "success"
            elif entry.complexity == "medium":
                accent_color = "warning"
            elif entry.complexity == "high":
                accent_color = "accent"

            card = HeuristicCard(
                title=entry.name,
                category=entry.category,
                description=entry.description,
                complexity=entry.complexity.upper(),
                accent=accent_color,
                checked=False
            )
            # Armazena o ID da heurística no próprio objeto para facilitar a recuperação
            card.setProperty("heuristic_id", entry.id)
            card.toggled.connect(self._on_card_toggled)

            self.cards_layout.addWidget(card)
            self.cards[entry.id] = card

        self.cards_layout.addStretch()
        self.scroll_area.setWidget(self.scroll_widget)
        list_layout.addWidget(self.scroll_area, 1)

        # ── Coluna da Direita: Referência Teórica/Educacional ────────────
        self.edu_group = QGroupBox("Guia de Heurísticas de Roteamento e Espectro")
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
            <h3 style="color: {COLORS.accent}; margin-top:0px;">Algoritmos RMSA e Benchmarks</h3>
            <hr style="border: 0; border-top: 1px solid {COLORS.border}; margin-bottom: 12px;">
            
            <p>O problema de <b>Roteamento e Alocação de Espectro (RMSA)</b> em Redes Ópticas Elásticas (EONs) 
            é conhecido por ser NP-Completo. Devido a isso, algoritmos heurísticos rápidos e eficientes são 
            amplamente aplicados em controladores de rede em tempo real.</p>
            
            <h4 style="color: {COLORS.info}; margin-bottom: 4px; margin-top: 14px;">1. Categorias de Heurísticas</h4>
            <ul>
                <li><b>Runtime (Tempo de Execução)</b>: Heurísticas tradicionais que realizam buscas e cálculos dinâmicos nos recursos físicos da rede (ex: fragmentação espectral, balanceamento de carga). Exigem mais processamento por requisição.</li>
                <li><b>Masked (Máscara de Ação)</b>: Algoritmos estruturados com base em uma árvore de escolhas válidas pré-filtrada pelo simulador (vetores binários). São extremamente velozes e servem como referência de menor custo computacional.</li>
            </ul>
            
            <h4 style="color: {COLORS.info}; margin-bottom: 4px; margin-top: 14px;">2. Critérios de Otimização</h4>
            <ul>
                <li><b>Compactação (First-Fit)</b>: Agrupa slots de frequência no início da banda da fibra, deixando blocos vazios contíguos maiores para demandas futuras de alta taxa de transmissão.</li>
                <li><b>Consciência de QoT (QoT-Aware)</b>: Avalia o impacto físico das transmissões não-lineares (NLI) nas conexões vizinhas ativas, mitigando a derrubada acidental de canais estabelecidos.</li>
                <li><b>Fragmentação</b>: Reduz a fragmentação espectral na rede. A fragmentação ocorre quando slots livres ficam dispersos e isolados, impedindo a alocação de conexões que necessitam de blocos contíguos de banda.</li>
            </ul>

            <h4 style="color: {COLORS.warning}; margin-bottom: 4px; margin-top: 14px;">Importante para Comparação:</h4>
            <p>Selecione múltiplas heurísticas simultaneamente. Ao executar a simulação na aba 'Execução', 
            o simulador avaliará cada uma das heurísticas sob as mesmas condições de tráfego (semente comum), 
            gerando curvas comparativas de desempenho na aba 'Resultados'.</p>
        """)
        edu_layout.addWidget(self.edu_view)

        # Adiciona ao Splitter
        splitter.addWidget(self.list_container)
        splitter.addWidget(self.edu_group)
        splitter.setSizes([450, 350])

    def _on_card_toggled(self, checked: bool) -> None:
        """Informa à aplicação que houve alteração de seleção em um dos cartões."""
        self.state_changed.emit()

    def _apply_filters(self, *args) -> None:
        """Aplica os filtros de busca textual e de categoria sobre a lista de cartões."""
        search_text = self.search_input.text().strip().lower()
        category_filter = self.category_combo.currentText()

        # Percorre todos os cartões aplicando visibilidade
        for entry in HEURISTIC_CATALOG:
            card = self.cards.get(entry.id)
            if not card:
                continue

            # Critério 1: Categoria
            matches_category = True
            if category_filter == "Apenas Runtime":
                matches_category = (entry.category.lower() == "runtime")
            elif category_filter == "Apenas Masked":
                # Trata IDs padrão de masked ou a propriedade da categoria
                is_masked = (entry.category.lower() == "masked" or entry.id in ["select_first_fit_action", "select_random_action"])
                matches_category = is_masked

            # Critério 2: Texto
            matches_text = True
            if search_text:
                matches_text = (
                    search_text in entry.name.lower() or 
                    search_text in entry.description.lower()
                )

            # Aplica a visibilidade final
            card.setVisible(matches_category and matches_text)

    def load_state(self, state: GUIState) -> None:
        """Preenche o painel com as heurísticas selecionadas obtidas do estado global.

        Parameters
        ----------
        state : GUIState
            Estado da GUI contendo a lista de heurísticas selecionadas.
        """
        # Desconecta temporariamente o sinal para evitar loops infinitos durante carregamento
        for card in self.cards.values():
            card.toggled.disconnect(self._on_card_toggled)

        # Atualiza a seleção de cada cartão
        for heuristic_id, card in self.cards.items():
            card.setChecked(heuristic_id in state.selected_heuristics)

        # Reconecta os sinais
        for card in self.cards.values():
            card.toggled.connect(self._on_card_toggled)

    def update_state(self, state: GUIState) -> None:
        """Exporta a lista de heurísticas selecionadas de volta para o estado global.

        Parameters
        ----------
        state : GUIState
            Estado da GUI a ser atualizado.
        """
        selected_ids = []
        for heuristic_id, card in self.cards.items():
            if card.isChecked():
                selected_ids.append(heuristic_id)

        # Garante pelo menos uma selecionada por padrão caso o usuário desmarque todas
        if not selected_ids and HEURISTIC_CATALOG:
            selected_ids = [HEURISTIC_CATALOG[0].id]
            # Atualiza visualmente para o primeiro cartão
            self.cards[selected_ids[0]].setChecked(True)

        state.selected_heuristics = selected_ids
