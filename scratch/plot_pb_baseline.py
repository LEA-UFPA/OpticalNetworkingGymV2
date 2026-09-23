import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# Caminhos dos resumos
path_ff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\first_fit_09-09-2026_12h40\summary.csv"
path_daff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\daff_08-09-2026_10h40\summary.csv"

df_ff = pd.read_csv(path_ff)
df_daff = pd.read_csv(path_daff)

margins = sorted(df_ff['margin'].unique())

# Criar figura com subplots (2x2) para as 4 margens
fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
axes = axes.flatten()

# Função para IC 95%
n_episodes = 10
z = 1.96

def plot_line(ax, df, margin, label, color, marker, linestyle='-'):
    df_m = df[df['margin'] == margin].sort_values('load')
    if df_m.empty: return
    
    y = df_m['blocking_rate_mean']
    err = z * (df_m['blocking_rate_std'] / np.sqrt(n_episodes))
    
    # Prevenir zeros ou negativos na escala logarítmica
    y_plot = np.maximum(y, 1e-6)
    
    ax.errorbar(df_m['load'], y_plot, yerr=err, label=label,
                marker=marker, color=color, linestyle=linestyle,
                markersize=6, linewidth=2, capsize=3)

for i, m in enumerate(margins):
    ax = axes[i]
    
    plot_line(ax, df_ff, m, 'First Fit', '#d62728', 'D', '--')
    plot_line(ax, df_daff, m, 'DAFF', '#1f77b4', 'o', '-')
    
    ax.set_title(f'Margem = {m} dB', fontweight='bold')
    ax.set_yscale('log')
    ax.set_ylim(1e-5, 1e0)
    
    # Limites estéticos
    ax.grid(True, which="both", axis='y', linestyle=':', color='lightgray', alpha=0.7)
    ax.grid(True, which="major", axis='x', linestyle=':', color='lightgray', alpha=0.7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    if i >= 2:
        ax.set_xlabel('Carga de Tráfego (Erlangs)')
    if i % 2 == 0:
        ax.set_ylabel('Probabilidade de Bloqueio')
        
    ax.legend()

plt.suptitle('Probabilidade de Bloqueio na Admissão: First Fit vs DAFF\n(Nobel-EU | 10 episódios x 10.000 reqs | IC 95%)', 
             fontsize=16, fontweight='bold', y=1.02)

plt.tight_layout()

output_path = "pb_comparativo_baseline.png"
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Gráfico salvo em: {os.path.abspath(output_path)}")
