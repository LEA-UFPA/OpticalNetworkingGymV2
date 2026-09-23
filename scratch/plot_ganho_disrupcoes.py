import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

path_ff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\first_fit_09-09-2026_12h40\summary.csv"
path_daff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\daff_08-09-2026_10h40\summary.csv"

df_ff = pd.read_csv(path_ff)
df_daff = pd.read_csv(path_daff)

margins = sorted(df_ff['margin'].unique())

fig, ax = plt.subplots(figsize=(10, 6))

style_map = {
    0.0: {'color': '#1f77b4', 'marker': 'o', 'label': 'Margem = 0.0 dB'},
    1.0: {'color': '#2ca02c', 'marker': 's', 'label': 'Margem = 1.0 dB'},
    2.0: {'color': '#ff7f0e', 'marker': '^', 'label': 'Margem = 2.0 dB'},
    3.0: {'color': '#d62728', 'marker': 'D', 'label': 'Margem = 3.0 dB'}
}

for m in margins:
    df_m_ff = df_ff[df_ff['margin'] == m].sort_values('load').reset_index(drop=True)
    df_m_daff = df_daff[df_daff['margin'] == m].sort_values('load').reset_index(drop=True)
    
    if df_m_ff.empty or df_m_daff.empty: continue
    
    # Calcular o Ganho (Redução percentual de disrupções)
    disrupt_ff = df_m_ff['disrupted_mean']
    disrupt_daff = df_m_daff['disrupted_mean']
    
    # Evitar divisão por zero caso a heurística gulosa zere as disrupções (o que não ocorre)
    ganho_perc = np.where(disrupt_ff > 0, ((disrupt_ff - disrupt_daff) / disrupt_ff) * 100, 0)
    
    # Plotar
    ax.plot(df_m_ff['load'], ganho_perc, 
            label=style_map[m]['label'],
            color=style_map[m]['color'], marker=style_map[m]['marker'], 
            linestyle='-', markersize=8, linewidth=2)
            
    # Adicionar alguns rótulos nos pontos
    for j, val in enumerate(ganho_perc):
        if j % 2 == 1: # Anotar alternadamente
            ax.annotate(f"{val:.1f}%", (df_m_ff['load'][j], val), textcoords="offset points", xytext=(0,10), ha='center', fontsize=8, color=style_map[m]['color'], fontweight='bold')


ax.set_ylim(40, 105) # Escala de 40% a 105% para dar destaque
ax.set_xlim(90, 470)

# Linhas de referência (90% e 100%)
ax.axhline(y=100, color='gray', linestyle='-', linewidth=1.5, alpha=0.3)
ax.axhline(y=90, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='Redução de 90%')

ax.set_title('Ganho da Política DAFF na Redução de Disrupções\n(Comparado à Heurística Gulosa First Fit)', 
             fontweight='bold', pad=15, fontsize=14)
ax.set_xlabel('Carga de Tráfego (Erlangs)', labelpad=10)
ax.set_ylabel('Redução de Conexões Derrubadas (%)', labelpad=10)

ax.grid(True, which="both", axis='y', linestyle=':', color='lightgray', alpha=0.5)
ax.grid(True, which="major", axis='x', linestyle=':', color='lightgray', alpha=0.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax.legend(loc='lower right', framealpha=1.0, edgecolor='lightgray')

plt.tight_layout()

output_png = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\plot\ganho_reducao_disrupcoes_baseline.png"
plt.savefig(output_png, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Gráfico salvo em: {os.path.abspath(output_png)}")
