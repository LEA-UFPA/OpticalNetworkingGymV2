#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_result_plots.py
========================
Script automatizado para geração de gráficos analíticos e comparativos de desempenho
entre o First Fit Tradicional (FF) e o First Fit ciente de QoT (FF_QoT / DAFF Relaxada).

Atende rigorosamente aos requisitos:
  1. Probabilidade de Bloqueio na Admissão:
     - Não inclui disrupções no cálculo (apenas bloqueios na admissão: rejected_by_agent / processed).
     - Eixo Y em escala logarítmica no intervalo de 10⁻⁵ até 10¹ (com formatação exata $10^{x}$).
     - Linha de referência horizontal tracejada em 10⁻¹ (10%).
     - Cores e marcadores idênticos ao modelo:
         * Margem = 0.0 dB: Azul ('#1f77b4', círculo 'o')
         * Margem = 1.0 dB: Verde ('#2ca02c', quadrado 's')
         * Margem = 2.0 dB: Laranja ('#ff7f0e', triângulo '^')
         * Margem = 3.0 dB: Vermelho ('#d62728', losango 'D')
     - Gráficos gerados para First-Fit, FF_QoT (DAFF) e Comparativo Direto.
  2. Disrupção de Serviços:
     - Calculada normalmente e comparada para todas as cargas (100 a 500 Erlang).
     - Gráficos de taxa de disrupção (fração e escala log) e contagem absoluta de conexões derrubadas.
  3. Gráficos de Tradeoff e Custo de SLA:
     - Barras empilhadas (Bloqueio na Admissão vs Disrupção).
     - Custo ponderado de SLA (5x para conexões derrubadas).
     - Taxa de atendimento e perda efetiva total.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Caminhos base do projeto
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "results"
COMPARISON_PLOTS_DIR = RESULTS_DIR / "comparacao" / "plots"
GLOBAL_PLOTS_DIR = PROJECT_ROOT / "plots"


# Configuração de Estilo Visual Refinado (padrão IEEE / JOCN / Artigo)
MARGIN_STYLES = {
    0.0: {"color": "#1f77b4", "marker": "o", "label": "Margem = 0.0 dB", "ls": "-"},
    1.0: {"color": "#2ca02c", "marker": "s", "label": "Margem = 1.0 dB", "ls": "-"},
    2.0: {"color": "#ff7f0e", "marker": "^", "label": "Margem = 2.0 dB", "ls": "-"},
    3.0: {"color": "#d62728", "marker": "D", "label": "Margem = 3.0 dB", "ls": "-"},
}


def apply_plot_theme():
    """Aplica configuração visual padrão idêntica aos gráficos de referência."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 11,
        "axes.edgecolor": "#cccccc",
        "axes.linewidth": 0.8,
        "grid.color": "#f0f0f0",
        "grid.linewidth": 0.6,
        "grid.linestyle": ":",
        "figure.titlesize": 12.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 11.0,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 9.5,
    })


def style_axis(ax: plt.Axes, grid_both: bool = True):
    """Configura o fundo, bordas e grade do eixo."""
    ax.set_facecolor("#ffffff")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    if grid_both:
        ax.grid(True, which="both", axis="both", linestyle=":", color="#eeeeee", alpha=0.8)
    else:
        ax.grid(True, which="both", axis="y", linestyle="--", color="#eeeeee", alpha=0.5)


def save_figure(fig: plt.Figure, output_dirs: list[Path], filename_stem: str):
    """Salva a figura em múltiplos diretórios nos formatos PNG (300 DPI) e PDF."""
    for out_dir in output_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        png_path = out_dir / f"{filename_stem}.png"
        pdf_path = out_dir / f"{filename_stem}.pdf"
        fig.savefig(png_path, bbox_inches="tight", dpi=300)
        fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Salvo: {filename_stem}.png / .pdf")


def find_latest_summary(heuristic_prefix: str) -> Path | None:
    """Busca o summary.csv mais recente para o prefixo da heurística."""
    if not RESULTS_DIR.exists():
        return None
    matches = []
    for p in RESULTS_DIR.iterdir():
        if p.is_dir() and p.name.startswith(heuristic_prefix):
            summary_file = p / "summary.csv"
            if summary_file.exists():
                try:
                    df_test = pd.read_csv(summary_file)
                    if len(df_test) >= 4:
                        matches.append(p)
                except Exception:
                    pass
    if not matches:
        return None
    latest_dir = sorted(matches, key=lambda d: d.stat().st_mtime)[-1]
    return latest_dir / "summary.csv"


# =========================================================================
# 1. GRÁFICO ESPECÍFICO: PROBABILIDADE DE BLOQUEIO NA ADMISSÃO (LOG 10⁻⁵ A 10¹)
# =========================================================================
def plot_admission_blocking_probability_log(
    df: pd.DataFrame,
    title_policy_name: str,
    subtitle_detail: str,
    output_dirs: list[Path],
    filename_stem: str,
    y_min: float = 1e-5,
    y_max: float = 1e1,
):
    """
    Gera o gráfico de Probabilidade de Bloqueio na Admissão estritamente no estilo da imagem de exemplo:
      - Eixo Y em escala log de 10⁻⁵ até 10¹
      - Não inclui disrupções no cálculo (usa rejected_by_agent / processed)
      - Linha tracejada horizontal em 10⁻¹ (10%)
      - Marcadores e cores por margem
    """
    fig, ax = plt.subplots(figsize=(9.6, 6.4), dpi=220)
    fig.patch.set_facecolor("#fafafa")
    style_axis(ax, grid_both=True)

    loads = sorted(df["load"].unique())
    ax.set_xticks(loads)
    ax.set_xticklabels([f"{int(l)}" for l in loads])
    ax.set_xlim(loads[0] - 20, loads[-1] + 20)

    # Configuração de escala Log no eixo Y de 10^-5 a 10^1
    ax.set_yscale("log")
    ax.set_ylim(y_min, y_max)

    # Localizadores e Formatadores de escala log
    ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=10))
    ax.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
    ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext())

    margins = sorted(df["margin"].unique())

    for m in margins:
        cfg = MARGIN_STYLES.get(m, {"color": "#333333", "marker": "o", "label": f"Margem = {m:.1f} dB", "ls": "-"})
        sub = df[df["margin"] == m].sort_values("load")

        # Bloqueio estrito de admissão (sem disrupções)
        # rejected_by_agent / processed (ou sub["blocking_rate"])
        blocking_vals = sub["blocking_rate"].values.astype(float)

        # Clampa valores 0 para o piso y_min para tocar a linha base inferior
        plot_vals = np.where(blocking_vals <= 0, y_min, blocking_vals)

        ax.plot(
            sub["load"].values,
            plot_vals,
            color=cfg["color"],
            marker=cfg["marker"],
            linestyle=cfg["ls"],
            linewidth=2.2,
            markersize=7.5,
            label=cfg["label"],
        )

    # Linha de referência tracejada de 10^-1 (10%)
    ax.axhline(
        0.1,
        color="#888888",
        linestyle="--",
        linewidth=1.2,
        alpha=0.85,
        label=r"Limite $10^{-1}$ (10%)",
    )

    ax.set_title(
        f"Probabilidade de Bloqueio na Admissão — {title_policy_name}\n{subtitle_detail}",
        pad=14,
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Carga de tráfego (Erlang)", labelpad=8)
    ax.set_ylabel("Probabilidade de Bloqueio na Admissão (Fração)", labelpad=8)
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cccccc", loc="lower right", fontsize=9.5)

    plt.tight_layout()
    save_figure(fig, output_dirs, filename_stem)


# =========================================================================
# 2. COMPARATIVO DIRETO DE BLOQUEIO DE ADMISSÃO EM LOG (FF vs FF_QoT)
# =========================================================================
def plot_comparative_admission_blocking_log(
    df_ff: pd.DataFrame,
    df_daff: pd.DataFrame,
    output_dirs: list[Path],
    filename_stem: str = "comparative_admission_blocking_probability_log",
    y_min: float = 1e-5,
    y_max: float = 1e1,
):
    """Compara a probabilidade de bloqueio na admissão (FF tracejado vs FF_QoT sólido) em escala log 10⁻⁵ a 10¹."""
    fig, ax = plt.subplots(figsize=(10.5, 6.6), dpi=220)
    fig.patch.set_facecolor("#fafafa")
    style_axis(ax, grid_both=True)

    loads = sorted(df_daff["load"].unique())
    ax.set_xticks(loads)
    ax.set_xticklabels([f"{int(l)}" for l in loads])
    ax.set_xlim(loads[0] - 20, loads[-1] + 20)

    ax.set_yscale("log")
    ax.set_ylim(y_min, y_max)
    ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=10))
    ax.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
    ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext())

    margins = sorted(df_daff["margin"].unique())

    for m in margins:
        cfg = MARGIN_STYLES.get(m, {"color": "#333333", "marker": "o", "label": f"Margem = {m:.1f} dB"})
        sub_ff = df_ff[df_ff["margin"] == m].sort_values("load")
        sub_daff = df_daff[df_daff["margin"] == m].sort_values("load")

        pb_ff = np.where(sub_ff["blocking_rate"].values <= 0, y_min, sub_ff["blocking_rate"].values)
        pb_daff = np.where(sub_daff["blocking_rate"].values <= 0, y_min, sub_daff["blocking_rate"].values)

        # FF (Tracejado com marcadores ocos/menores)
        ax.plot(
            sub_ff["load"].values,
            pb_ff,
            color=cfg["color"],
            marker=cfg["marker"],
            linestyle="--",
            linewidth=1.8,
            markersize=6.0,
            alpha=0.7,
            label=f"FF (Margem {m:.1f} dB)",
        )

        # FF_QoT (Sólido com marcadores cheios)
        ax.plot(
            sub_daff["load"].values,
            pb_daff,
            color=cfg["color"],
            marker=cfg["marker"],
            linestyle="-",
            linewidth=2.4,
            markersize=7.5,
            label=f"FF_QoT (Margem {m:.1f} dB)",
        )

    ax.axhline(0.1, color="#888888", linestyle=":", linewidth=1.2, alpha=0.85, label=r"Limite $10^{-1}$ (10%)")

    ax.set_title(
        "Comparativo de Probabilidade de Bloqueio na Admissão (FF vs FF_QoT)\n"
        "Linha Tracejada: FF Tradicional | Linha Sólida: FF_QoT (Nobel-EU | 10.000 req/ponto)",
        pad=14,
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Carga de tráfego (Erlang)", labelpad=8)
    ax.set_ylabel("Probabilidade de Bloqueio na Admissão (Fração)", labelpad=8)
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cccccc", loc="lower right", fontsize=8.5, ncol=2)

    plt.tight_layout()
    save_figure(fig, output_dirs, filename_stem)


# =========================================================================
# 3. GRÁFICOS DE DISRUPÇÃO DE SERVIÇOS (COMPARAÇÃO PARA TODAS AS CARGAS)
# =========================================================================
def plot_disruption_rate_all_loads(
    df_ff: pd.DataFrame,
    df_daff: pd.DataFrame,
    output_dirs: list[Path],
    filename_stem: str = "comparative_service_disruption_rate_all_loads",
):
    """Gera o gráfico comparativo da Taxa de Disrupção de Serviços (Fração) para todas as cargas e margens."""
    fig, ax = plt.subplots(figsize=(10.0, 6.4), dpi=220)
    fig.patch.set_facecolor("#fafafa")
    style_axis(ax, grid_both=True)

    loads = sorted(df_daff["load"].unique())
    ax.set_xticks(loads)
    ax.set_xticklabels([f"{int(l)}" for l in loads])
    ax.set_xlim(loads[0] - 20, loads[-1] + 20)

    margins = sorted(df_daff["margin"].unique())

    for m in margins:
        cfg = MARGIN_STYLES.get(m, {"color": "#333333", "marker": "o", "label": f"Margem = {m:.1f} dB"})
        sub_ff = df_ff[df_ff["margin"] == m].sort_values("load")
        sub_daff = df_daff[df_daff["margin"] == m].sort_values("load")

        # Fração de disrupção
        dis_ff = sub_ff["disruption_rate"].values
        dis_daff = sub_daff["disruption_rate"].values

        ax.plot(
            sub_ff["load"].values,
            dis_ff,
            color=cfg["color"],
            marker=cfg["marker"],
            linestyle="--",
            linewidth=1.8,
            markersize=6.5,
            alpha=0.75,
            label=f"FF (Margem {m:.1f} dB)",
        )

        ax.plot(
            sub_daff["load"].values,
            dis_daff,
            color=cfg["color"],
            marker=cfg["marker"],
            linestyle="-",
            linewidth=2.4,
            markersize=7.5,
            label=f"FF_QoT (Margem {m:.1f} dB)",
        )

    ax.set_title(
        "Taxa de Disrupção de Serviços (Conexões Ativas Derrubadas) vs Carga\n"
        "Linha Tracejada: FF Tradicional | Linha Sólida: FF_QoT (Nobel-EU | 10.000 req/ponto)",
        pad=14,
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Carga de tráfego (Erlang)", labelpad=8)
    ax.set_ylabel("Taxa de Disrupção de Serviços (Fração)", labelpad=8)
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cccccc", loc="upper right", fontsize=8.8, ncol=2)

    plt.tight_layout()
    save_figure(fig, output_dirs, filename_stem)


def plot_disruption_rate_log_scale(
    df_ff: pd.DataFrame,
    df_daff: pd.DataFrame,
    output_dirs: list[Path],
    filename_stem: str = "comparative_service_disruption_rate_log",
    y_min: float = 1e-5,
    y_max: float = 1e0,
):
    """Gera a Taxa de Disrupção em escala logarítmica (10⁻⁵ a 10⁰) para análise de sensibilidade em baixas disrupções."""
    fig, ax = plt.subplots(figsize=(10.0, 6.4), dpi=220)
    fig.patch.set_facecolor("#fafafa")
    style_axis(ax, grid_both=True)

    loads = sorted(df_daff["load"].unique())
    ax.set_xticks(loads)
    ax.set_xticklabels([f"{int(l)}" for l in loads])
    ax.set_xlim(loads[0] - 20, loads[-1] + 20)

    ax.set_yscale("log")
    ax.set_ylim(y_min, y_max)
    ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=8))
    ax.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
    ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext())

    margins = sorted(df_daff["margin"].unique())

    for m in margins:
        cfg = MARGIN_STYLES.get(m, {"color": "#333333", "marker": "o", "label": f"Margem = {m:.1f} dB"})
        sub_ff = df_ff[df_ff["margin"] == m].sort_values("load")
        sub_daff = df_daff[df_daff["margin"] == m].sort_values("load")

        dis_ff = np.where(sub_ff["disruption_rate"].values <= 0, y_min, sub_ff["disruption_rate"].values)
        dis_daff = np.where(sub_daff["disruption_rate"].values <= 0, y_min, sub_daff["disruption_rate"].values)

        ax.plot(
            sub_ff["load"].values,
            dis_ff,
            color=cfg["color"],
            marker=cfg["marker"],
            linestyle="--",
            linewidth=1.8,
            markersize=6.5,
            alpha=0.75,
            label=f"FF (Margem {m:.1f} dB)",
        )

        ax.plot(
            sub_daff["load"].values,
            dis_daff,
            color=cfg["color"],
            marker=cfg["marker"],
            linestyle="-",
            linewidth=2.4,
            markersize=7.5,
            label=f"FF_QoT (Margem {m:.1f} dB)",
        )

    ax.set_title(
        "Taxa de Disrupção de Serviços em Escala Logarítmica ($10^{-5}$ a $10^{0}$)\n"
        "Destaque para a mitigação de disrupções em margens 2.0 dB e 3.0 dB",
        pad=14,
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Carga de tráfego (Erlang)", labelpad=8)
    ax.set_ylabel("Taxa de Disrupção (Fração - Escala Log)", labelpad=8)
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cccccc", loc="lower right", fontsize=8.8, ncol=2)

    plt.tight_layout()
    save_figure(fig, output_dirs, filename_stem)


def plot_individual_disruption_rate(
    df: pd.DataFrame,
    title_policy_name: str,
    subtitle_detail: str,
    output_dirs: list[Path],
    filename_stem: str,
    is_log: bool = False,
    y_min: float = 1e-5,
    y_max: float = 1e0,
):
    """Gera o gráfico de Taxa de Disrupção individual para uma única heurística."""
    fig, ax = plt.subplots(figsize=(9.6, 6.4), dpi=220)
    fig.patch.set_facecolor("#fafafa")
    style_axis(ax, grid_both=True)

    loads = sorted(df["load"].unique())
    ax.set_xticks(loads)
    ax.set_xticklabels([f"{int(l)}" for l in loads])
    ax.set_xlim(loads[0] - 20, loads[-1] + 20)

    if is_log:
        ax.set_yscale("log")
        ax.set_ylim(y_min, y_max)
        ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=8))
        ax.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
        ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext())
        ylabel = "Taxa de Disrupção de Serviços (Fração - Escala Log)"
    else:
        max_rate = df["disruption_rate"].max()
        ax.set_ylim(-0.01, max(max_rate * 1.15, 0.05))
        ylabel = "Taxa de Disrupção de Serviços (Fração)"

    margins = sorted(df["margin"].unique())
    for m in margins:
        cfg = MARGIN_STYLES.get(m, {"color": "#333333", "marker": "o", "label": f"Margem = {m:.1f} dB", "ls": "-"})
        sub = df[df["margin"] == m].sort_values("load")
        rates = sub["disruption_rate"].values.astype(float)
        if is_log:
            rates = np.where(rates <= 0, y_min, rates)

        ax.plot(
            sub["load"].values,
            rates,
            color=cfg["color"],
            marker=cfg["marker"],
            linestyle=cfg["ls"],
            linewidth=2.2,
            markersize=7.5,
            label=cfg["label"],
        )

    ax.set_title(
        f"Taxa de Disrupção de Serviços — {title_policy_name}\n{subtitle_detail}",
        pad=14,
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Carga de tráfego (Erlang)", labelpad=8)
    ax.set_ylabel(ylabel, labelpad=8)
    loc = "lower right" if is_log else "upper right"
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cccccc", loc=loc, fontsize=9.5)

    plt.tight_layout()
    save_figure(fig, output_dirs, filename_stem)


def plot_individual_disrupted_counts(
    df: pd.DataFrame,
    title_policy_name: str,
    subtitle_detail: str,
    output_dirs: list[Path],
    filename_stem: str,
):
    """Gera o gráfico de Quantidade Bruta de Conexões Derrubadas para uma única heurística."""
    fig, ax = plt.subplots(figsize=(9.6, 6.4), dpi=220)
    fig.patch.set_facecolor("#fafafa")
    style_axis(ax, grid_both=True)

    loads = sorted(df["load"].unique())
    ax.set_xticks(loads)
    ax.set_xticklabels([f"{int(l)}" for l in loads])
    ax.set_xlim(loads[0] - 20, loads[-1] + 20)

    max_cnt = df["disrupted"].max()
    ax.set_ylim(-10, max_cnt * 1.12)

    margins = sorted(df["margin"].unique())
    for m in margins:
        cfg = MARGIN_STYLES.get(m, {"color": "#333333", "marker": "o", "label": f"Margem = {m:.1f} dB", "ls": "-"})
        sub = df[df["margin"] == m].sort_values("load")

        ax.plot(
            sub["load"].values,
            sub["disrupted"].values,
            color=cfg["color"],
            marker=cfg["marker"],
            linestyle=cfg["ls"],
            linewidth=2.2,
            markersize=7.5,
            label=cfg["label"],
        )

    ax.set_title(
        f"Quantidade Bruta de Serviços Disrompidos — {title_policy_name}\n{subtitle_detail}",
        pad=14,
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Carga de tráfego (Erlang)", labelpad=8)
    ax.set_ylabel("Quantidade de Conexões Derrubadas", labelpad=8)
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cccccc", loc="upper right", fontsize=9.5)

    plt.tight_layout()
    save_figure(fig, output_dirs, filename_stem)


def plot_disrupted_counts_comparison(
    df_ff: pd.DataFrame,
    df_daff: pd.DataFrame,
    output_dirs: list[Path],
    filename_stem: str = "comparative_disrupted_counts_all_loads",
):
    """Gera o comparativo em linhas da contagem absoluta de conexões derrubadas para todas as cargas."""
    fig, ax = plt.subplots(figsize=(10.0, 6.2), dpi=220)
    fig.patch.set_facecolor("#fafafa")
    style_axis(ax, grid_both=True)

    loads = sorted(df_daff["load"].unique())
    ax.set_xticks(loads)
    ax.set_xticklabels([f"{int(l)}" for l in loads])
    ax.set_xlim(loads[0] - 20, loads[-1] + 20)

    margins = sorted(df_daff["margin"].unique())

    for m in margins:
        cfg = MARGIN_STYLES.get(m, {"color": "#333333", "marker": "o", "label": f"Margem = {m:.1f} dB"})
        sub_ff = df_ff[df_ff["margin"] == m].sort_values("load")
        sub_daff = df_daff[df_daff["margin"] == m].sort_values("load")

        cnt_ff = sub_ff["disrupted"].values
        cnt_daff = sub_daff["disrupted"].values

        ax.plot(
            sub_ff["load"].values,
            cnt_ff,
            color=cfg["color"],
            marker=cfg["marker"],
            linestyle="--",
            linewidth=1.8,
            markersize=6.5,
            alpha=0.75,
            label=f"FF (Margem {m:.1f} dB)",
        )

        ax.plot(
            sub_daff["load"].values,
            cnt_daff,
            color=cfg["color"],
            marker=cfg["marker"],
            linestyle="-",
            linewidth=2.4,
            markersize=7.5,
            label=f"FF_QoT (Margem {m:.1f} dB)",
        )

    ax.set_title(
        "Quantidade Bruta de Serviços Disrompidos (Conexões Derrubadas) vs Carga\n"
        "Linha Tracejada: FF Tradicional | Linha Sólida: FF_QoT (Nobel-EU | 10.000 req/ponto)",
        pad=14,
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Carga de tráfego (Erlang)", labelpad=8)
    ax.set_ylabel("Quantidade de Conexões Derrubadas", labelpad=8)
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cccccc", loc="upper right", fontsize=8.8, ncol=2)

    plt.tight_layout()
    save_figure(fig, output_dirs, filename_stem)


# =========================================================================
# 4. GRÁFICOS DE TRADEOFF E BARRAS
# =========================================================================
def plot_comparative_disruptions_0db_3db(df_ff: pd.DataFrame, df_daff: pd.DataFrame, output_dirs: list[Path]):
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=220)
    fig.patch.set_facecolor("#fafafa")
    style_axis(ax, grid_both=False)

    selected_margins = [0.0, 3.0]
    sub_ff = df_ff[df_ff["margin"].isin(selected_margins)]
    sub_daff = df_daff[df_daff["margin"].isin(selected_margins)]

    loads = sorted(sub_daff["load"].unique())
    x = np.arange(len(loads))
    width = 0.19

    series_config = [
        {"margin": 0.0, "type": "legacy", "label": "FF (Margem 0.0 dB)", "color": "#d62728", "edge": "#a50f15", "hatch": "", "ls": "-", "offset": -1.5 * width},
        {"margin": 0.0, "type": "daff",   "label": "FF_QoT (Margem 0.0 dB)", "color": "#1f77b4", "edge": "#08519c", "hatch": "", "ls": "-", "offset": -0.5 * width},
        {"margin": 3.0, "type": "legacy", "label": "FF (Margem 3.0 dB - Tracejado)", "color": "#ff9999", "edge": "#d62728", "hatch": "//", "ls": "--", "offset": 0.5 * width},
        {"margin": 3.0, "type": "daff",   "label": "FF_QoT (Margem 3.0 dB - Tracejado)", "color": "#9ecae1", "edge": "#1f77b4", "hatch": "//", "ls": "--", "offset": 1.5 * width},
    ]

    max_val = 0
    for item in series_config:
        m = item["margin"]
        if item["type"] == "legacy":
            df_cur = sub_ff[sub_ff["margin"] == m].sort_values("load")
            text_color = "#a50f15" if m == 0.0 else "#d62728"
        else:
            df_cur = sub_daff[sub_daff["margin"] == m].sort_values("load")
            text_color = "#08519c" if m == 0.0 else "#1f77b4"

        disruptions = df_cur["disrupted"].values
        max_val = max(max_val, np.max(disruptions) if len(disruptions) > 0 else 0)

        rects = ax.bar(
            x + item["offset"], disruptions, width,
            label=item["label"],
            color=item["color"], edgecolor=item["edge"], hatch=item["hatch"], linestyle=item["ls"], alpha=0.9
        )

        for rect in rects:
            h = rect.get_height()
            if h >= 0:
                ax.annotate(
                    f"{int(h)}",
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=text_color
                )

    ax.set_title(
        "Comparativo Bruto de Disrupções de Serviços (Margens 0.0 dB e 3.0 dB)\n"
        "Vermelho: FF | Azul: FF_QoT | Tracejado: Margem 3.0 dB (Nobel-EU)",
        pad=14, fontsize=11, fontweight="bold"
    )
    ax.set_xlabel("Carga de tráfego (Erlang)", labelpad=8)
    ax.set_ylabel("Quantidade Bruta de Serviços Disrompidos (Conexões Derrubadas)", labelpad=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(l)}" for l in loads])
    ax.set_ylim(0, max_val * 1.15)
    ax.legend(frameon=True, edgecolor="#cccccc", loc="upper right", fontsize=9.0)

    plt.tight_layout()
    save_figure(fig, output_dirs, "01_comparative_disruptions_legacy_ff_vs_daff_0db_3db")


def plot_tradeoff_loss_decomposition_0db_3db(df_ff: pd.DataFrame, df_daff: pd.DataFrame, output_dirs: list[Path]):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=220)
    fig.patch.set_facecolor("#fafafa")

    loads = sorted(df_daff["load"].unique())
    x = np.arange(len(loads))
    width = 0.35

    for idx, m in enumerate([0.0, 3.0]):
        ax = ax1 if m == 0.0 else ax2
        style_axis(ax, grid_both=False)

        sub_leg = df_ff[df_ff["margin"] == m].sort_values("load")
        sub_daff = df_daff[df_daff["margin"] == m].sort_values("load")

        pb_leg = sub_leg["rejected_by_agent"].values
        dis_leg = sub_leg["disrupted"].values
        total_leg = pb_leg + dis_leg

        pb_daff = sub_daff["rejected_by_agent"].values
        dis_daff = sub_daff["disrupted"].values
        total_daff = pb_daff + dis_daff

        ax.bar(x - width/2, pb_leg, width, label="FF: Bloqueio na Admissão", color="#fcae91", edgecolor="#d62728")
        ax.bar(x - width/2, dis_leg, width, bottom=pb_leg, label="FF: Conexões Derrubadas (Disrupção)", color="#d62728", edgecolor="#a50f15", hatch="//")

        ax.bar(x + width/2, pb_daff, width, label="FF_QoT: Bloqueio na Admissão", color="#9ecae1", edgecolor="#1f77b4")
        ax.bar(x + width/2, dis_daff, width, bottom=pb_daff, label="FF_QoT: Conexões Derrubadas (Disrupção)", color="#1f77b4", edgecolor="#08519c", hatch="//")

        for i_bar, tot in enumerate(total_leg):
            if tot > 0:
                ax.annotate(f"{int(tot)}", xy=(x[i_bar] - width/2, tot), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#a50f15")

        for i_bar, tot in enumerate(total_daff):
            if tot > 0:
                ax.annotate(f"{int(tot)}", xy=(x[i_bar] + width/2, tot), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#08519c")

        ax.set_title(f"Decomposição da Perda Total (Margem {m:.1f} dB)", pad=14, fontsize=11, fontweight="bold")
        ax.set_xlabel("Carga de tráfego (Erlang)", labelpad=8)
        ax.set_ylabel("Quantidade de Serviços Afetados (Perda Total)", labelpad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(l)}" for l in loads])
        max_tot = max(np.max(total_leg) if len(total_leg) > 0 else 0, np.max(total_daff) if len(total_daff) > 0 else 0)
        ax.set_ylim(0, max_tot * 1.18)
        ax.legend(frameon=True, edgecolor="#cccccc", loc="upper left", fontsize=8.0)

    fig.suptitle("Tradeoff Visual: Decomposição da Perda Total (Bloqueio na Admissão vs Disrupções)\nFF vs FF_QoT (Nobel-EU | 10.000 req/ponto)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, output_dirs, "03_tradeoff_loss_decomposition_stacked_0db_3db")


def plot_tradeoff_sla_cost(df_ff: pd.DataFrame, df_daff: pd.DataFrame, output_dirs: list[Path], alpha_penalty: float = 5.0):
    fig, ax_sla = plt.subplots(figsize=(9.5, 6.2), dpi=220)
    fig.patch.set_facecolor("#fafafa")
    style_axis(ax_sla, grid_both=True)

    loads = sorted(df_daff["load"].unique())
    ax_sla.set_xticks(loads)
    ax_sla.set_xticklabels([f"{int(l)}" for l in loads])

    linestyles = {0.0: "-", 1.0: "-.", 2.0: ":", 3.0: "--"}

    for m in [0.0, 3.0]:
        sub_leg = df_ff[df_ff["margin"] == m].sort_values("load")
        sub_daff = df_daff[df_daff["margin"] == m].sort_values("load")

        sla_cost_leg = (sub_leg["blocking_rate"] + alpha_penalty * sub_leg["disruption_rate"]) * 100.0
        sla_cost_daff = (sub_daff["blocking_rate"] + alpha_penalty * sub_daff["disruption_rate"]) * 100.0

        ls = linestyles[m]

        ax_sla.plot(
            sub_leg["load"], sla_cost_leg,
            color="#d62728", marker="s", linestyle=ls, linewidth=2.0, markersize=6.5,
            label=f"FF (Margem {m:.1f} dB)"
        )
        ax_sla.plot(
            sub_daff["load"], sla_cost_daff,
            color="#1f77b4", marker="o", linestyle=ls, linewidth=2.2, markersize=7.0,
            label=f"FF_QoT (Margem {m:.1f} dB)"
        )

    ax_sla.set_title(
        f"Impacto Real no Operador: Índice de Perda de SLA (Penalidade de Disrupção = {int(alpha_penalty)}x)\n"
        f"Custo Total = Bloqueio de Admissão + {int(alpha_penalty)} × (Conexões Derrubadas)",
        pad=14, fontsize=11, fontweight="bold"
    )
    ax_sla.set_xlabel("Carga de tráfego (Erlang)", labelpad=8)
    ax_sla.set_ylabel("Índice de Custo / Penalidade de SLA (%)", labelpad=8)
    ax_sla.legend(frameon=True, edgecolor="#cccccc", loc="upper left", fontsize=9.0)

    plt.tight_layout()
    save_figure(fig, output_dirs, "05_tradeoff_sla_penalty_cost_5x")


def plot_effective_loss_rate_comparison(df_ff: pd.DataFrame, df_daff: pd.DataFrame, output_dirs: list[Path]):
    fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=220)
    fig.patch.set_facecolor("#fafafa")
    style_axis(ax, grid_both=True)

    loads = sorted(df_daff["load"].unique())
    ax.set_xticks(loads)
    ax.set_xticklabels([f"{int(l)}" for l in loads])

    margins = sorted(df_daff["margin"].unique())
    for m in margins:
        cfg = MARGIN_STYLES[m]
        sub_ff = df_ff[df_ff["margin"] == m].sort_values("load")
        sub_daff = df_daff[df_daff["margin"] == m].sort_values("load")

        ax.plot(sub_ff["load"], sub_ff["effective_loss_rate"] * 100.0,
                color=cfg["color"], marker=cfg["marker"], linestyle="--",
                linewidth=1.8, markersize=6.0, alpha=0.75, label=f"FF (Margem {m:.1f} dB)")
        ax.plot(sub_daff["load"], sub_daff["effective_loss_rate"] * 100.0,
                color=cfg["color"], marker=cfg["marker"], linestyle="-",
                linewidth=2.2, markersize=7.0, label=f"FF_QoT (Margem {m:.1f} dB)")

    ax.set_title("Taxa de Perda Efetiva Total (Bloqueio + Disrupções)\n(Linha Tracejada: FF | Linha Sólida: FF_QoT)", pad=14, fontsize=11, fontweight="bold")
    ax.set_xlabel("Carga de tráfego (Erlang)", labelpad=8)
    ax.set_ylabel("Taxa de Perda Efetiva (%)", labelpad=8)
    ax.legend(frameon=True, edgecolor="#cccccc", loc="upper left", fontsize=8.5, ncol=2)

    plt.tight_layout()
    save_figure(fig, output_dirs, "08_comparative_effective_loss_rate")


def plot_served_rate_comparison(df_ff: pd.DataFrame, df_daff: pd.DataFrame, output_dirs: list[Path]):
    fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=220)
    fig.patch.set_facecolor("#fafafa")
    style_axis(ax, grid_both=True)

    loads = sorted(df_daff["load"].unique())
    ax.set_xticks(loads)
    ax.set_xticklabels([f"{int(l)}" for l in loads])

    margins = sorted(df_daff["margin"].unique())
    for m in margins:
        cfg = MARGIN_STYLES[m]
        sub_ff = df_ff[df_ff["margin"] == m].sort_values("load")
        sub_daff = df_daff[df_daff["margin"] == m].sort_values("load")

        ax.plot(sub_ff["load"], sub_ff["served_rate"] * 100.0,
                color=cfg["color"], marker=cfg["marker"], linestyle="--",
                linewidth=1.8, markersize=6.0, alpha=0.75, label=f"FF (Margem {m:.1f} dB)")
        ax.plot(sub_daff["load"], sub_daff["served_rate"] * 100.0,
                color=cfg["color"], marker=cfg["marker"], linestyle="-",
                linewidth=2.2, markersize=7.0, label=f"FF_QoT (Margem {m:.1f} dB)")

    ax.set_title("Taxa de Serviços Atendidos com Sucesso (Completados sem Queda)\n(Linha Tracejada: FF | Linha Sólida: FF_QoT)", pad=14, fontsize=11, fontweight="bold")
    ax.set_xlabel("Carga de tráfego (Erlang)", labelpad=8)
    ax.set_ylabel("Taxa de Atendimento com Sucesso (%)", labelpad=8)
    ax.legend(frameon=True, edgecolor="#cccccc", loc="lower left", fontsize=8.5, ncol=2)

    plt.tight_layout()
    save_figure(fig, output_dirs, "09_comparative_served_rate")


# =========================================================================
# MAIN
# =========================================================================
def main():
    parser = argparse.ArgumentParser(description="Gera gráficos de resultados da simulação baseados nos scripts de referência.")
    parser.add_argument("--csv-daff", type=str, default=None, help="Caminho para o summary.csv da heurística DAFF")
    parser.add_argument("--csv-ff", type=str, default=None, help="Caminho para o summary.csv da heurística First Fit")
    args = parser.parse_args()

    apply_plot_theme()

    csv_daff_path = Path(args.csv_daff) if args.csv_daff else find_latest_summary("daff_")
    csv_ff_path = Path(args.csv_ff) if args.csv_ff else find_latest_summary("first_fit_")

    if not csv_daff_path or not csv_daff_path.exists():
        print(f"[ERRO] Arquivo de resultados DAFF não encontrado em: {csv_daff_path}")
        sys.exit(1)

    if not csv_ff_path or not csv_ff_path.exists():
        print(f"[ERRO] Arquivo de resultados First Fit não encontrado em: {csv_ff_path}")
        sys.exit(1)

    print("=" * 80)
    print("GERACAO DE GRAFICOS DE RESULTADOS - LOG 10^-5 A 10^1 E DISRUPCOES")
    print("=" * 80)
    print(f"Resultados DAFF (FF_QoT) : {csv_daff_path}")
    print(f"Resultados First Fit (FF): {csv_ff_path}")
    print(f"Diretorio de Comparacao  : {COMPARISON_PLOTS_DIR}")
    print(f"Diretorio Global         : {GLOBAL_PLOTS_DIR}")
    print("=" * 80)

    df_daff = pd.read_csv(csv_daff_path)
    df_ff = pd.read_csv(csv_ff_path)

    def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
        rename_map = {
            "blocking_rate_mean": "blocking_rate",
            "served_rate_mean": "served_rate",
            "effective_loss_rate_mean": "effective_loss_rate",
            "disrupted_mean": "disrupted",
            "disruption_rate_mean": "disruption_rate",
            "bandwidth_blocking_rate_mean": "bandwidth_blocking_rate",
            "avg_network_occupancy_mean": "avg_network_occupancy",
            "max_link_occupancy_mean": "max_link_occupancy",
            "k0_pct_mean": "k0_pct",
            "k1_pct_mean": "k1_pct",
            "k2_pct_mean": "k2_pct",
            "avg_osnr_margin_db_mean": "avg_osnr_margin_db",
            "avg_slots_per_service_mean": "avg_slots_per_service",
            "avg_spectral_efficiency_mean": "avg_spectral_efficiency",
        }
        for old_col, new_col in rename_map.items():
            if old_col in df.columns and new_col not in df.columns:
                df[new_col] = df[old_col]
        if "rejected_by_agent" not in df.columns:
            reqs = df["requests_per_episode"] if "requests_per_episode" in df.columns else 10000
            df["rejected_by_agent"] = df["blocking_rate"] * reqs
        return df

    df_daff = normalize_columns(df_daff)
    df_ff = normalize_columns(df_ff)

    target_dirs = [COMPARISON_PLOTS_DIR, GLOBAL_PLOTS_DIR]
    daff_plots_dir = csv_daff_path.parent / "plots"
    ff_plots_dir = csv_ff_path.parent / "plots"

    # 1. Gráficos Específicos de Probabilidade de Bloqueio na Admissão (Escala Log 10^-5 a 10^1)
    print("[1/8] Gerando Probabilidade de Bloqueio na Admissao em Log (10^-5 a 10^1)...")
    # 1.1 First Fit (Padrão Oficial)
    plot_admission_blocking_probability_log(
        df_ff,
        title_policy_name="First-Fit Legada",
        subtitle_detail="Simulação de 23/08/2026 (first_fit_23-08-2026_00h34 | Nobel-EU | 10.000 req/ep)",
        output_dirs=[ff_plots_dir, GLOBAL_PLOTS_DIR, COMPARISON_PLOTS_DIR],
        filename_stem="blocking_probability_admission_log_first_fit",
        y_min=1e-5,
        y_max=1e1,
    )
    plot_admission_blocking_probability_log(
        df_ff,
        title_policy_name="First-Fit Legada",
        subtitle_detail="Simulação de 23/08/2026 (first_fit_23-08-2026_00h34 | Nobel-EU | 10.000 req/ep)",
        output_dirs=[ff_plots_dir],
        filename_stem="pb_admission_log",
        y_min=1e-5,
        y_max=1e1,
    )
    plot_admission_blocking_probability_log(
        df_ff,
        title_policy_name="First-Fit Legada",
        subtitle_detail="Simulação de 23/08/2026 (first_fit_23-08-2026_00h34 | Nobel-EU | 10.000 req/ep)",
        output_dirs=[ff_plots_dir],
        filename_stem="blocking_rate_vs_load",
        y_min=1e-5,
        y_max=1e1,
    )

    # 1.2 DAFF Relaxada / FF_QoT (Padrão Oficial)
    plot_admission_blocking_probability_log(
        df_daff,
        title_policy_name="FF_QoT (DAFF Relaxada)",
        subtitle_detail="Simulação de 23/08/2026 (daff_23-08-2026_01h07 | Nobel-EU | 10.000 req/ep)",
        output_dirs=[daff_plots_dir, GLOBAL_PLOTS_DIR, COMPARISON_PLOTS_DIR],
        filename_stem="blocking_probability_admission_log_daff_relaxada",
        y_min=1e-5,
        y_max=1e1,
    )
    plot_admission_blocking_probability_log(
        df_daff,
        title_policy_name="FF_QoT (DAFF Relaxada)",
        subtitle_detail="Simulação de 23/08/2026 (daff_23-08-2026_01h07 | Nobel-EU | 10.000 req/ep)",
        output_dirs=[daff_plots_dir],
        filename_stem="pb_admission_log",
        y_min=1e-5,
        y_max=1e1,
    )
    plot_admission_blocking_probability_log(
        df_daff,
        title_policy_name="FF_QoT (DAFF Relaxada)",
        subtitle_detail="Simulação de 23/08/2026 (daff_23-08-2026_01h07 | Nobel-EU | 10.000 req/ep)",
        output_dirs=[daff_plots_dir],
        filename_stem="blocking_rate_vs_load",
        y_min=1e-5,
        y_max=1e1,
    )

    # 1.3 Comparativo Direto Log
    print("[2/8] Gerando Comparativo Direto de Bloqueio na Admissao em Log...")
    plot_comparative_admission_blocking_log(
        df_ff,
        df_daff,
        output_dirs=target_dirs,
        filename_stem="comparative_blocking_probability_admission_log",
        y_min=1e-5,
        y_max=1e1,
    )

    # 2. Gráficos de Disrupção de Serviços (Comparados para todas as cargas)
    print("[3/8] Gerando Taxa de Disrupcao de Servicos para todas as cargas...")
    # 2.1 First Fit Individual (Linear e Log)
    plot_individual_disruption_rate(
        df_ff,
        title_policy_name="First-Fit Legada",
        subtitle_detail="Simulação de 23/08/2026 (first_fit_23-08-2026_00h34 | Nobel-EU | 10.000 req/ep)",
        output_dirs=[ff_plots_dir, GLOBAL_PLOTS_DIR, COMPARISON_PLOTS_DIR],
        filename_stem="disruption_rate_first_fit",
        is_log=False,
    )
    plot_individual_disruption_rate(
        df_ff,
        title_policy_name="First-Fit Legada",
        subtitle_detail="Simulação de 23/08/2026 (first_fit_23-08-2026_00h34 | Nobel-EU | 10.000 req/ep)",
        output_dirs=[ff_plots_dir, GLOBAL_PLOTS_DIR, COMPARISON_PLOTS_DIR],
        filename_stem="disruption_rate_log_first_fit",
        is_log=True,
    )
    plot_individual_disrupted_counts(
        df_ff,
        title_policy_name="First-Fit Legada",
        subtitle_detail="Simulação de 23/08/2026 (first_fit_23-08-2026_00h34 | Nobel-EU | 10.000 req/ep)",
        output_dirs=[ff_plots_dir, GLOBAL_PLOTS_DIR, COMPARISON_PLOTS_DIR],
        filename_stem="disrupted_counts_first_fit",
    )

    # 2.2 DAFF Relaxada / FF_QoT Individual (Linear e Log)
    plot_individual_disruption_rate(
        df_daff,
        title_policy_name="FF_QoT (DAFF Relaxada)",
        subtitle_detail="Simulação de 23/08/2026 (daff_23-08-2026_01h07 | Nobel-EU | 10.000 req/ep)",
        output_dirs=[daff_plots_dir, GLOBAL_PLOTS_DIR, COMPARISON_PLOTS_DIR],
        filename_stem="disruption_rate_daff_relaxada",
        is_log=False,
    )
    plot_individual_disruption_rate(
        df_daff,
        title_policy_name="FF_QoT (DAFF Relaxada)",
        subtitle_detail="Simulação de 23/08/2026 (daff_23-08-2026_01h07 | Nobel-EU | 10.000 req/ep)",
        output_dirs=[daff_plots_dir, GLOBAL_PLOTS_DIR, COMPARISON_PLOTS_DIR],
        filename_stem="disruption_rate_log_daff_relaxada",
        is_log=True,
    )
    plot_individual_disrupted_counts(
        df_daff,
        title_policy_name="FF_QoT (DAFF Relaxada)",
        subtitle_detail="Simulação de 23/08/2026 (daff_23-08-2026_01h07 | Nobel-EU | 10.000 req/ep)",
        output_dirs=[daff_plots_dir, GLOBAL_PLOTS_DIR, COMPARISON_PLOTS_DIR],
        filename_stem="disrupted_counts_daff_relaxada",
    )

    # 2.3 Comparativos Diretos (FF vs FF_QoT)
    plot_disruption_rate_all_loads(df_ff, df_daff, target_dirs)
    print("[4/8] Gerando Taxa de Disrupcao de Servicos em Escala Log...")
    plot_disruption_rate_log_scale(df_ff, df_daff, target_dirs, y_min=1e-5, y_max=1e0)
    print("[5/8] Gerando Quantidade Absoluta de Conexoes Derrubadas...")
    plot_disrupted_counts_comparison(df_ff, df_daff, target_dirs)

    # 3. Gráficos de Tradeoff e Perda Efetiva
    print("[6/8] Gerando Comparativo Bruto de Disrupcoes 0.0 dB vs 3.0 dB...")
    plot_comparative_disruptions_0db_3db(df_ff, df_daff, target_dirs)

    print("[7/8] Gerando Decomposicao da Perda Total (Barras Empilhadas)...")
    plot_tradeoff_loss_decomposition_0db_3db(df_ff, df_daff, target_dirs)

    print("[8/8] Gerando Indice Ponderado de Custo SLA (5x)...")
    plot_tradeoff_sla_cost(df_ff, df_daff, target_dirs, alpha_penalty=5.0)
    plot_effective_loss_rate_comparison(df_ff, df_daff, target_dirs)
    plot_served_rate_comparison(df_ff, df_daff, target_dirs)

    print("=" * 80)
    print("Todos os graficos foram gerados e salvos com sucesso!")
    print(f"Diretorio de Comparacao : {COMPARISON_PLOTS_DIR}")
    print(f"Diretorio Global       : {GLOBAL_PLOTS_DIR}")
    print(f"Diretorio First Fit    : {ff_plots_dir}")
    print(f"Diretorio DAFF         : {daff_plots_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
