import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

path_ff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\first_fit_09-09-2026_12h40\episodes.csv"
path_daff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\daff_16-09-2026_13h20\episodes.csv"

df_ff = pd.read_csv(path_ff)
df_daff = pd.read_csv(path_daff)

cols_mod = ['mod_bpsk', 'mod_qpsk', 'mod_8qam', 'mod_16qam', 'mod_32qam', 'mod_64qam']

df_grouped_ff = df_ff.groupby(['margin', 'load'])[cols_mod].mean().reset_index()
df_grouped_daff = df_daff.groupby(['margin', 'load'])[cols_mod].mean().reset_index()

margins = sorted(df_ff['margin'].unique())

# 2 linhas (FF e DAFF) x 4 colunas (Margens)
fig, axes = plt.subplots(2, 4, figsize=(24, 12), sharex=True, sharey=True)

colors = ['#d73027', '#fc8d59', '#fee090', '#e0f3f8', '#91bfdb', '#4575b4']
labels = ['BPSK', 'QPSK', '8-QAM', '16-QAM', '32-QAM', '64-QAM']

def plot_subplot(ax, df_grouped, m, title_prefix):
    df_m = df_grouped[df_grouped['margin'] == m].sort_values('load')
    loads = df_m['load'].astype(str).values
    data = df_m[cols_mod].values
    bottoms = np.zeros(len(loads))
    
    for j, col in enumerate(cols_mod):
        bars = ax.bar(loads, data[:, j], label=labels[j] if title_prefix=="First Fit" and m==0.0 else "", 
                      bottom=bottoms, color=colors[j], edgecolor='black', alpha=0.8)
        bottoms += data[:, j]
        
        for bar in bars:
            height = bar.get_height()
            if height > 150: # Exibir números se houver um espaço razoável
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_y() + height/2, f'{int(height)}', 
                        ha='center', va='center', color='black', fontsize=7, fontweight='bold')
    
    ax.set_title(f'{title_prefix} (Margem {m} dB)', fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# Preencher a primeira linha com First Fit
for i, m in enumerate(margins):
    plot_subplot(axes[0, i], df_grouped_ff, m, "First Fit")
    
# Preencher a segunda linha com DAFF
for i, m in enumerate(margins):
    plot_subplot(axes[1, i], df_grouped_daff, m, "DAFF")

# Ajustes dos eixos
for i in range(4):
    axes[1, i].set_xlabel('Carga (Erlangs)')
axes[0, 0].set_ylabel('Nº Modulações (Média)')
axes[1, 0].set_ylabel('Nº Modulações (Média)')

# Legenda global
handles, lgd_labels = axes[0,0].get_legend_handles_labels()
fig.legend(handles, lgd_labels, loc='upper center', bbox_to_anchor=(0.5, 0.96), ncol=6, frameon=False, fontsize=14)

plt.suptitle('Comparação de Uso do Espectro: First Fit vs DAFF\n', 
             fontsize=18, fontweight='bold', y=1.02)

plt.tight_layout(rect=[0, 0, 1, 0.93])

output_png = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\plot\modulacoes_comparativo_painel.png"
plt.savefig(output_png, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Gráfico salvo em: {os.path.abspath(output_png)}")
