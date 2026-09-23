import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

path_ff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\first_fit_09-09-2026_12h40\summary.csv"
path_daff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\daff_08-09-2026_10h40\summary.csv"

df_ff = pd.read_csv(path_ff)
df_daff = pd.read_csv(path_daff)

margins = sorted(df_ff['margin'].unique())

fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True)
axes = axes.flatten()

bar_width = 15 # largura da barra (o eixo x vai de 100 a 450, então espaçamento é 50)

for i, m in enumerate(margins):
    ax = axes[i]
    
    df_m_ff = df_ff[df_ff['margin'] == m].sort_values('load')
    df_m_daff = df_daff[df_daff['margin'] == m].sort_values('load')
    
    x = df_m_ff['load'].values
    
    y_ff = df_m_ff['disrupted_mean'].values
    y_daff = df_m_daff['disrupted_mean'].values
    
    # Posições das barras
    pos_ff = x - bar_width/2
    pos_daff = x + bar_width/2
    
    # Plotar as barras
    bars_ff = ax.bar(pos_ff, y_ff, bar_width, label='First Fit', color='#d62728', alpha=0.8, edgecolor='black', hatch='//')
    bars_daff = ax.bar(pos_daff, y_daff, bar_width, label='DAFF', color='#1f77b4', alpha=0.9, edgecolor='black')
    
    # Adicionar os valores numéricos em cima das barras (se maior que zero)
    for bar in bars_ff:
        yval = bar.get_height()
        if yval > 0:
            ax.text(bar.get_x() + bar.get_width()/2, yval + (ax.get_ylim()[1]*0.02), f'{int(yval)}', ha='center', va='bottom', fontsize=8, rotation=90)
            
    for bar in bars_daff:
        yval = bar.get_height()
        if yval > 0:
            ax.text(bar.get_x() + bar.get_width()/2, yval + (ax.get_ylim()[1]*0.02), f'{int(yval)}', ha='center', va='bottom', fontsize=8)
    
    ax.set_title(f'Margem = {m} dB', fontweight='bold')
    
    # Configurações do eixo
    ax.set_xticks(x)
    ax.grid(True, axis='y', linestyle='--', color='gray', alpha=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    if i >= 2:
        ax.set_xlabel('Carga de Tráfego (Erlangs)')
    if i % 2 == 0:
        ax.set_ylabel('Conexões Derrubadas (Média)')
        
    ax.legend()

plt.suptitle('Comparativo de Disrupções (Conexões Derrubadas)\nFirst Fit vs DAFF (Nobel-EU | 10.000 req/ep)', 
             fontsize=16, fontweight='bold', y=1.02)

plt.tight_layout()

output_png = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\plot\disrupcoes_comparativo_baseline.png"
plt.savefig(output_png, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Gráfico salvo em: {os.path.abspath(output_png)}")
