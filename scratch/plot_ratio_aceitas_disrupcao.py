import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

path_ff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\first_fit_09-09-2026_12h40\summary.csv"
path_daff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\daff_08-09-2026_10h40\summary.csv"

df_ff = pd.read_csv(path_ff)
df_daff = pd.read_csv(path_daff)

# Calcular a métrica: (Total Aceitas e Servidas) / (Total Disrupções)
# served_mean representa as requisições que chegaram ao fim com sucesso.
# disrupted_mean representa as que foram derrubadas.
# Se disrupted == 0, vamos definir o ratio como o total de servidas (para evitar divisão por zero, embora aqui não tenha zero exato)

def calc_ratio(df):
    df = df.copy()
    # Calcular o valor absoluto de requisições servidas com sucesso
    df['served_mean'] = df['served_rate_mean'] * df['requests_per_episode']
    
    # Usa np.where para evitar divisão por zero
    df['ratio_aceitas_por_queda'] = np.where(df['disrupted_mean'] > 0, 
                                             df['served_mean'] / df['disrupted_mean'], 
                                             df['served_mean'])
    return df

df_ff = calc_ratio(df_ff)
df_daff = calc_ratio(df_daff)

margins = sorted(df_ff['margin'].unique())

fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True, sharey=True)
axes = axes.flatten()

# Cores e Estilos
color_ff = '#d62728' # Vermelho
color_daff = '#1f77b4' # Azul

for i, m in enumerate(margins):
    ax = axes[i]
    
    df_m_ff = df_ff[df_ff['margin'] == m].sort_values('load')
    df_m_daff = df_daff[df_daff['margin'] == m].sort_values('load')
    
    x = df_m_ff['load'].values
    y_ff = df_m_ff['ratio_aceitas_por_queda'].values
    y_daff = df_m_daff['ratio_aceitas_por_queda'].values
    
    ax.plot(x, y_daff, label='DAFF', color=color_daff, marker='o', linestyle='-', linewidth=2, markersize=8)
    ax.plot(x, y_ff, label='First Fit', color=color_ff, marker='s', linestyle='--', linewidth=2, markersize=8, markerfacecolor='none')
    
    # Anotar alguns valores para dar noção de grandeza
    for j, val in enumerate(y_daff):
        if j % 2 == 0: # Anotar a cada 2 pontos para não poluir
            ax.annotate(f"{int(val)}x", (x[j], y_daff[j]), textcoords="offset points", xytext=(0,10), ha='center', fontsize=8, color=color_daff, fontweight='bold')
            
    for j, val in enumerate(y_ff):
        if j % 2 == 0:
            ax.annotate(f"{int(val)}x", (x[j], y_ff[j]), textcoords="offset points", xytext=(0,-15), ha='center', fontsize=8, color=color_ff, fontweight='bold')

    
    ax.set_title(f'Margem = {m} dB', fontweight='bold')
    ax.set_yscale('log') # Escala Logarítmica porque a diferença é brutal
    
    ax.grid(True, which="both", axis='y', linestyle=':', color='gray', alpha=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    if i >= 2:
        ax.set_xlabel('Carga de Tráfego (Erlangs)')
    if i % 2 == 0:
        ax.set_ylabel('Requisições Servidas por Disrupção\n(Escala Log)')
        
    if i == 0:
        ax.legend()

plt.suptitle('Relação "Custo-Benefício": Conexões Servidas para cada Conexão Derrubada\n(Quanto maior, melhor)', 
             fontsize=16, fontweight='bold', y=1.03)

plt.tight_layout()

output_png = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\plot\ratio_aceitas_disrupcoes_baseline.png"
plt.savefig(output_png, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Gráfico salvo em: {os.path.abspath(output_png)}")
