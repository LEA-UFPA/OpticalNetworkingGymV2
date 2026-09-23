import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

path_ff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\first_fit_09-09-2026_12h40\summary.csv"
path_daff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\daff_08-09-2026_10h40\summary.csv"

df_ff = pd.read_csv(path_ff)
df_daff = pd.read_csv(path_daff)

fig, ax = plt.subplots(figsize=(10, 6))

style_map = {
    0.0: {'color': '#1f77b4', 'marker': 'o', 'label': '0.0 dB'},
    1.0: {'color': '#2ca02c', 'marker': 's', 'label': '1.0 dB'},
    2.0: {'color': '#ff7f0e', 'marker': '^', 'label': '2.0 dB'},
    3.0: {'color': '#d62728', 'marker': 'D', 'label': '3.0 dB'}
}

n = 10
z = 1.96
margins = [0.0, 1.0, 2.0, 3.0]

for m in margins:
    # --- DAFF (Linhas Sólidas, Marcadores Preenchidos) ---
    df_m_daff = df_daff[df_daff['margin'] == m].sort_values('load')
    if not df_m_daff.empty:
        y_daff = np.maximum(df_m_daff['blocking_rate_mean'], 1e-6)
        ax.plot(df_m_daff['load'], y_daff, 
                label=f"DAFF ({style_map[m]['label']})",
                color=style_map[m]['color'], marker=style_map[m]['marker'], 
                linestyle='-', markersize=7, linewidth=2)

    # --- First Fit (Linhas Tracejadas, Marcadores Vazados) ---
    df_m_ff = df_ff[df_ff['margin'] == m].sort_values('load')
    if not df_m_ff.empty:
        y_ff = np.maximum(df_m_ff['blocking_rate_mean'], 1e-6)
        ax.plot(df_m_ff['load'], y_ff, 
                label=f"First Fit ({style_map[m]['label']})",
                color=style_map[m]['color'], marker=style_map[m]['marker'], 
                linestyle='--', markerfacecolor='none',
                markersize=7, linewidth=2)

ax.set_yscale('log')
ax.set_ylim(1e-5, 1e1)
ax.set_xlim(90, 470)
ax.axhline(y=0.1, color='gray', linestyle='--', linewidth=1.2)

ax.set_title('Probabilidade de Bloqueio Comparativa (DAFF vs First Fit)\nNobel-EU | 10 episodios x 10,000 req/ep', 
             fontweight='bold', pad=15)
ax.set_xlabel('Carga de trafego (Erlang)', labelpad=10)
ax.set_ylabel('Probabilidade de Bloqueio na Admissao (Fracao)', labelpad=10)

ax.grid(True, which="both", axis='y', linestyle=':', color='lightgray', alpha=0.5)
ax.grid(True, which="major", axis='x', linestyle=':', color='lightgray', alpha=0.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_color('lightgray')
ax.spines['left'].set_color('lightgray')

# Reorganizar a legenda em duas colunas (DAFF de um lado, FF do outro)
ax.legend(ncol=2, loc='lower right', framealpha=1.0, edgecolor='lightgray', fontsize='small')
plt.tight_layout()

output_png = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\plot\pb_comparativo_overlay_baseline.png"
plt.savefig(output_png, dpi=300, bbox_inches='tight', facecolor='white')
