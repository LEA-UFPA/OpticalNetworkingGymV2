import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# Caminho do episodes.csv do First Fit
path_ff_episodes = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\first_fit_09-09-2026_12h40\episodes.csv"
df = pd.read_csv(path_ff_episodes)

# Agrupar por margem e carga, calculando a MÉDIA do uso das modulações nos episódios
cols_mod = ['mod_bpsk', 'mod_qpsk', 'mod_8qam', 'mod_16qam', 'mod_32qam', 'mod_64qam']
df_grouped = df.groupby(['margin', 'load'])[cols_mod].mean().reset_index()

margins = sorted(df['margin'].unique())

fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharex=True, sharey=True)
axes = axes.flatten()

# Cores para as modulações (gradiente do menos eficiente pro mais eficiente)
colors = ['#d73027', '#fc8d59', '#fee090', '#e0f3f8', '#91bfdb', '#4575b4']
labels = ['BPSK', 'QPSK', '8-QAM', '16-QAM', '32-QAM', '64-QAM']

for i, m in enumerate(margins):
    ax = axes[i]
    df_m = df_grouped[df_grouped['margin'] == m].sort_values('load')
    
    loads = df_m['load'].astype(str).values
    
    # Dados brutos das médias
    data = df_m[cols_mod].values
    
    bottoms = np.zeros(len(loads))
    
    for j, col in enumerate(cols_mod):
        bars = ax.bar(loads, data[:, j], label=labels[j], bottom=bottoms, color=colors[j], edgecolor='black', alpha=0.8)
        bottoms += data[:, j]
        
        # Colocar o texto do número dentro de TODAS as barras que possuam valor maior que 0
        for bar in bars:
            height = bar.get_height()
            if height > 0: # Exibir todos os números maiores que 0
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_y() + height/2, f'{int(height)}', 
                        ha='center', va='center', color='black', fontsize=6, fontweight='bold')
    ax.set_title(f'Margem = {m} dB', fontweight='bold')
    ax.set_ylim(0, 10500) # Espaço extra no topo da escala
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    if i >= 2:
        ax.set_xlabel('Carga de Tráfego (Erlangs)')
    if i % 2 == 0:
        ax.set_ylabel('Nº de Modulações Aceitas (Média)')

# Usar apenas uma legenda para todos os subgráficos
handles, lgd_labels = ax.get_legend_handles_labels()
fig.legend(handles, lgd_labels, loc='upper center', bbox_to_anchor=(0.5, 0.95), ncol=6, frameon=False, fontsize=12)

plt.suptitle('Perfil de Modulações Utilizadas - First Fit\n(Nobel-EU | 10.000 req/ep)', 
             fontsize=16, fontweight='bold', y=1.03)

plt.tight_layout(rect=[0, 0, 1, 0.92]) # Ajustar espaço para a legenda global no topo

output_png = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\plot\modulacoes_ff_baseline.png"
plt.savefig(output_png, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Gráfico salvo em: {os.path.abspath(output_png)}")
