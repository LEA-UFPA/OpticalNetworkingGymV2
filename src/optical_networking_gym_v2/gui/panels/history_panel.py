"""Painel de Histórico de Simulações.

Permite ao usuário navegar pelo histórico de execuções anteriores,
visualizar tabelas de resultados brutos, matriz de alocação de slots,
renomear, excluir e exportar simulações salvas.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QListWidget, QListWidgetItem, QTableWidget, QTableWidgetItem,
    QHeaderView, QSplitter, QFileDialog, QMessageBox, QGroupBox,
    QInputDialog, QFrame, QTabWidget,
)

from optical_networking_gym_v2.gui.theme import COLORS, FONT_FAMILY
from optical_networking_gym_v2.gui.controllers.history_manager import HistoryManager, SimulationRecord
from optical_networking_gym_v2.gui.widgets.spectrum_viewer import SpectrumViewer


class HistoryPanel(QWidget):
    """Painel para gerenciamento e navegação do histórico de simulações."""

    record_selected = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self.history_manager: HistoryManager | None = None
        self._current_record: SimulationRecord | None = None

        # Layout principal horizontal com divisor (Splitter)
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(16)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        # ── Coluna Esquerda: Lista de Histórico e Ações ──────────────────
        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(12)

        history_group = QGroupBox("📜 Histórico de Simulações")
        history_group_layout = QVBoxLayout(history_group)
        history_group_layout.setContentsMargins(8, 20, 8, 8)

        self.records_list = QListWidget()
        self.records_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.records_list.currentRowChanged.connect(self._on_selection_changed)
        self.records_list.setStyleSheet(f"""
            QListWidget {{
                background-color: {COLORS.input_bg};
                border: 1px solid {COLORS.border};
                border-radius: 6px;
            }}
            QListWidget::item {{
                padding: 10px;
                border-bottom: 1px solid {COLORS.border_light};
            }}
            QListWidget::item:selected {{
                background-color: {COLORS.primary};
                color: #ffffff;
                font-weight: bold;
            }}
        """)
        history_group_layout.addWidget(self.records_list)
        left_layout.addWidget(history_group, 1)

        # Botões de Ação na Lista
        btn_group = QGroupBox("Gerenciamento")
        btn_group.setStyleSheet("QGroupBox { margin-top: 4px; padding-top: 16px; }")
        btn_layout = QVBoxLayout(btn_group)
        btn_layout.setContentsMargins(8, 8, 8, 8)
        btn_layout.setSpacing(6)

        btn_row1 = QHBoxLayout()
        self.rename_btn = QPushButton("✏️ Renomear")
        self.rename_btn.clicked.connect(self._rename_selected)
        btn_row1.addWidget(self.rename_btn)

        self.delete_btn = QPushButton("🗑️ Excluir")
        self.delete_btn.setProperty("class", "danger")
        self.delete_btn.style().unpolish(self.delete_btn)
        self.delete_btn.style().polish(self.delete_btn)
        self.delete_btn.clicked.connect(self._delete_selected)
        btn_row1.addWidget(self.delete_btn)
        btn_layout.addLayout(btn_row1)

        btn_row2 = QHBoxLayout()
        self.export_csv_btn = QPushButton("📄 Exportar CSV")
        self.export_csv_btn.clicked.connect(self._export_csv)
        btn_row2.addWidget(self.export_csv_btn)

        self.export_json_btn = QPushButton("📦 Exportar JSON")
        self.export_json_btn.clicked.connect(self._export_json)
        btn_row2.addWidget(self.export_json_btn)
        btn_layout.addLayout(btn_row2)

        left_layout.addWidget(btn_group)

        # ── Coluna Direita: Detalhes do Registro Selecionado ─────────────
        right_container = QWidget()
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(12)

        # Header do Registro
        self.info_group = QGroupBox("Informações da Simulação")
        info_layout = QVBoxLayout(self.info_group)
        info_layout.setContentsMargins(12, 20, 12, 12)

        self.info_label = QLabel("Selecione um registro na lista ao lado.")
        self.info_label.setWordWrap(True)
        self.info_label.setStyleSheet(f"font-size: 11px; color: {COLORS.text};")
        info_layout.addWidget(self.info_label)
        right_layout.addWidget(self.info_group)

        # Sub-abas de Detalhes (Resultados Brutos / Espectro)
        self.details_tabs = QTabWidget()

        # Aba 1: Tabela de Resultados
        table_tab = QWidget()
        table_tab_layout = QVBoxLayout(table_tab)
        table_tab_layout.setContentsMargins(0, 8, 0, 0)

        self.results_table = QTableWidget()
        self.results_table.setColumnCount(7)
        self.results_table.setHorizontalHeaderLabels([
            "Carga (Erlang)",
            "Margem (dB)",
            "Heurística",
            "Bloqueio (Serv)",
            "Bloqueio (Bits)",
            "Disrupções",
            "Tempo"
        ])
        self.results_table.setAlternatingRowColors(True)
        self.results_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.results_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.results_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.setStyleSheet(f"""
            QTableWidget {{
                background-color: {COLORS.input_bg};
                gridline-color: {COLORS.border};
                border-radius: 6px;
            }}
        """)
        table_tab_layout.addWidget(self.results_table)
        self.details_tabs.addTab(table_tab, "📋 Resultados")

        # Aba 2: Espectro
        spectrum_tab = QWidget()
        spectrum_tab_layout = QVBoxLayout(spectrum_tab)
        spectrum_tab_layout.setContentsMargins(0, 8, 0, 0)

        self.spectrum_viewer = SpectrumViewer(self)
        spectrum_tab_layout.addWidget(self.spectrum_viewer)
        self.details_tabs.addTab(spectrum_tab, "🔲 Espectro")

        right_layout.addWidget(self.details_tabs, 1)

        # Montar Splitter
        splitter.addWidget(left_container)
        splitter.addWidget(right_container)
        splitter.setSizes([350, 650])

    def setup_controllers(self, history_manager: HistoryManager) -> None:
        """Injeta a referência do HistoryManager e recarrega a lista."""
        self.history_manager = history_manager
        self.refresh_list()

    def refresh_list(self) -> None:
        """Recarrega os itens da lista de histórico."""
        self.records_list.clear()

        if not self.history_manager:
            return

        records = self.history_manager.get_records()
        for idx, rec in enumerate(records):
            item_text = f"{rec.name}\n📅 {rec.timestamp}"
            item = QListWidgetItem(item_text)
            item.setData(Qt.ItemDataRole.UserRole, idx)
            self.records_list.addItem(item)

        if records:
            self.records_list.setCurrentRow(0)
        else:
            self._on_selection_changed(-1)

    def _on_selection_changed(self, row: int) -> None:
        """Exibe as informações detalhadas do registro selecionado."""
        records = self.history_manager.get_records() if self.history_manager else []
        has_selection = (0 <= row < len(records))

        self.rename_btn.setEnabled(has_selection)
        self.delete_btn.setEnabled(has_selection)
        self.export_csv_btn.setEnabled(has_selection)
        self.export_json_btn.setEnabled(has_selection)

        if not has_selection:
            self._current_record = None
            self.info_label.setText("Nenhum registro selecionado.")
            self.results_table.setRowCount(0)
            self.spectrum_viewer.set_data(None)
            return

        rec = records[row]
        self._current_record = rec

        # Atualizar info label
        h_str = ", ".join(rec.heuristic_ids)
        cfg = rec.config
        load_str = f"{cfg.get('load', 'N/A')} Erlangs" if 'load' in cfg else "Varredura"

        self.info_label.setText(
            f"<b>Nome:</b> {rec.name}<br/>"
            f"<b>Data/Hora:</b> {rec.timestamp}<br/>"
            f"<b>Heurística(s):</b> {h_str}<br/>"
            f"<b>Cenário:</b> {cfg.get('topology_id', 'custom')} | "
            f"<b>Slots:</b> {cfg.get('num_spectrum_resources', 320)} | "
            f"<b>Carga:</b> {load_str}"
        )

        # Preencher tabela de resultados
        from optical_networking_gym_v2.gui.models.run_config import HEURISTIC_CATALOG
        h_names = {h.id: h.name for h in HEURISTIC_CATALOG}

        self.results_table.setRowCount(0)
        for res in rec.results:
            r_idx = self.results_table.rowCount()
            self.results_table.insertRow(r_idx)

            hid = res.get("heuristic_id", "unknown")
            hname = h_names.get(hid, hid)

            if res.get("status") == "error":
                b_str = "Erro"
                bb_str = "Erro"
                d_str = "Erro"
            else:
                b_str = f"{res.get('service_blocking_rate', 0.0) * 100:.2f}%"
                bb_str = f"{res.get('bit_rate_blocking_rate', 0.0) * 100:.2f}%"
                d_str = str(res.get("disrupted_services", 0))

            self.results_table.setItem(r_idx, 0, QTableWidgetItem(f"{res.get('load', 0.0):.1f}"))
            self.results_table.setItem(r_idx, 1, QTableWidgetItem(f"{res.get('margin', 0.0):.1f}"))
            self.results_table.setItem(r_idx, 2, QTableWidgetItem(hname))
            self.results_table.setItem(r_idx, 3, QTableWidgetItem(b_str))
            self.results_table.setItem(r_idx, 4, QTableWidgetItem(bb_str))
            self.results_table.setItem(r_idx, 5, QTableWidgetItem(d_str))
            self.results_table.setItem(r_idx, 6, QTableWidgetItem(f"{res.get('episode_time_s', 0.0):.2f}s"))

        # Atualizar mapa de espectro se disponível
        if rec.slot_allocation:
            self.spectrum_viewer.set_data(rec.slot_allocation)
        else:
            # Procura nos resultados individuais
            found_alloc = None
            for res in rec.results:
                if res.get("slot_allocation_snapshot"):
                    found_alloc = res["slot_allocation_snapshot"]
                    break
            self.spectrum_viewer.set_data(found_alloc)

    def _rename_selected(self) -> None:
        row = self.records_list.currentRow()
        if not self.history_manager or row < 0 or not self._current_record:
            return

        new_name, ok = QInputDialog.getText(
            self,
            "Renomear Registro",
            "Novo nome para o registro:",
            text=self._current_record.name,
        )
        if ok and new_name.strip():
            try:
                self.history_manager.rename_record(row, new_name.strip())
                self.refresh_list()
                self.records_list.setCurrentRow(row)
            except Exception as e:
                QMessageBox.critical(self, "Erro", f"Falha ao renomear: {e}")

    def _delete_selected(self) -> None:
        row = self.records_list.currentRow()
        if not self.history_manager or row < 0 or not self._current_record:
            return

        reply = QMessageBox.question(
            self,
            "Excluir Registro",
            f"Deseja realmente excluir '{self._current_record.name}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            try:
                self.history_manager.delete_record(row)
                self.refresh_list()
            except Exception as e:
                QMessageBox.critical(self, "Erro", f"Falha ao excluir: {e}")

    def _export_csv(self) -> None:
        row = self.records_list.currentRow()
        if not self.history_manager or row < 0 or not self._current_record:
            return

        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Exportar Histórico em CSV",
            f"{self._current_record.name}.csv",
            "Arquivos CSV (*.csv)"
        )
        if filepath:
            try:
                self.history_manager.export_record_csv(row, Path(filepath))
                QMessageBox.information(self, "Sucesso", "CSV exportado com sucesso!")
            except Exception as e:
                QMessageBox.critical(self, "Erro", f"Falha ao exportar CSV: {e}")

    def _export_json(self) -> None:
        row = self.records_list.currentRow()
        if not self.history_manager or row < 0 or not self._current_record:
            return

        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Exportar Histórico em JSON",
            f"{self._current_record.name}.json",
            "Arquivos JSON (*.json)"
        )
        if filepath:
            try:
                self.history_manager.export_record_json(row, Path(filepath))
                QMessageBox.information(self, "Sucesso", "JSON exportado com sucesso!")
            except Exception as e:
                QMessageBox.critical(self, "Erro", f"Falha ao exportar JSON: {e}")
