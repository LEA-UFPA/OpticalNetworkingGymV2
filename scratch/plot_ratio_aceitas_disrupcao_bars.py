import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

path_ff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\first_fit_09-09-2026_12h40\summary.csv"
path_daff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\daff_08-09-2026_10h40\summary.csv"

df_ff = pd.read_csv(path_ff)
df_daff = pd.read_csv(path_daff)

def calc_ratio(df):
    df = df.copy()
    df['served_mean'] = df['served_rate_mean'] * df['requests_per_episode']
    df['ratio_aceitas_por_queda'] = np.where(df['disrupted_mean'] > 0, 
                                             df['served_mean'] / df['disrupted_mean'], 
                                             df['served_mean'])
    return df

df_ff = calc_ratio(df_ff)
df_daff = calc_ratio(df_daff)

margins = sorted(df_ff['margin'].unique())

fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True, sharey=True)
axes = axes.flatten()

color_ff = '#d62728'
color_daff = '#1f77b4'
bar_width = 16

for i, m in enumerate(margins):
    ax = axes[i]
    
    df_m_ff = df_ff[df_ff['margin'] == m].sort_values('load')
    df_m_daff = df_daff[df_daff['margin'] == m].sort_values('load')
    
    x = df_m_ff['load'].values
    y_ff = df_m_ff['ratio_aceitas_por_queda'].values
    y_daff = df_m_daff['ratio_aceitas_por_queda'].values
    
    pos_daff = x - bar_width/2
    pos_ff = x + bar_width/2
    
    bars_daff = ax.bar(pos_daff, y_daff, bar_width, label='DAFF', color=color_daff, edgecolor='black', alpha=0.9)
    bars_ff = ax.bar(pos_ff, y_ff, bar_width, label='First Fit', color=color_ff, edgecolor='black', alpha=0.8, hatch='//')
    
    # Anotar os valores nas barras do DAFF e FF (escala linear)
    for bar in bars_daff:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, yval + (max(y_daff.max(), y_ff.max()) * 0.02), f'{int(yval)}', 
                ha='center', va='bottom', fontsize=8, color=color_daff, fontweight='bold', rotation=90)
                
    for bar in bars_ff:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, yval + (max(y_daff.max(), y_ff.max()) * 0.02), f'{int(yval)}', 
                ha='center', va='bottom', fontsize=8, color=color_ff, fontweight='bold', rotation=90)
    
    ax.set_title(f'Margem = {m} dB', fontweight='bold')
    
    # Adicionar espaço extra no topo da escala linear para o texto não cortar
    ax.set_ylim(0, max(y_daff.max(), y_ff.max()) * 1.3)
    ax.set_xticks(x)
    
    ax.grid(True, which="both", axis='y', linestyle=':', color='gray', alpha=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    if i >= 2:
        ax.set_xlabel('Carga de Tráfego (Erlangs)')
    if i % 2 == 0:
        ax.set_ylabel('Servidas por Disrupção')
        
    if i == 0:
        ax.legend(loc='upper right')

plt.suptitle('Relação "Custo-Benefício": Conexões Servidas para cada Conexão Derrubada\n(Quanto maior, melhor)', 
             fontsize=16, fontweight='bold', y=1.03)

plt.tight_layout()

output_png = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\plot\ratio_aceitas_disrupcoes_bars_baseline.png"
plt.savefig(output_png, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Gráfico salvo em: {os.path.abspath(output_png)}")
