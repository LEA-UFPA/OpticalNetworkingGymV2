import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# Caminho do resumo do First Fit na pasta baseline
path_ff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\first_fit_09-09-2026_12h40\summary.csv"
df = pd.read_csv(path_ff)

fig, ax = plt.subplots(figsize=(10, 6))

# Configuração de estilo idêntica ao anterior
style_map = {
    0.0: {'color': '#1f77b4', 'marker': 'o', 'label': 'Margem = 0.0 dB'},
    1.0: {'color': '#2ca02c', 'marker': 's', 'label': 'Margem = 1.0 dB'},
    2.0: {'color': '#ff7f0e', 'marker': '^', 'label': 'Margem = 2.0 dB'},
    3.0: {'color': '#d62728', 'marker': 'D', 'label': 'Margem = 3.0 dB'}
}

n = 10
z = 1.96
margins = [0.0, 1.0, 2.0, 3.0]

for m in margins:
    df_m = df[df['margin'] == m].sort_values('load')
    if df_m.empty: continue
    
    y = df_m['blocking_rate_mean']
    err = z * (df_m['blocking_rate_std'] / np.sqrt(n))
    
    y_plot = np.maximum(y, 1e-6)
    
    ax.errorbar(df_m['load'], y_plot, yerr=err, 
                label=style_map[m]['label'],
                color=style_map[m]['color'], 
                marker=style_map[m]['marker'], 
                linestyle='-',
                markersize=7, linewidth=2, capsize=4, capthick=1.5)

# Configurações do eixo
ax.set_yscale('log')
ax.set_ylim(1e-5, 1e1)
ax.set_xlim(90, 470)
ax.axhline(y=0.1, color='gray', linestyle='--', linewidth=1.2, label=r'Limite $10^{-1}$ (10%)')

# Título ajustado para First Fit
ax.set_title('Probabilidade de Bloqueio na Admissao - First Fit\nNobel-EU | 10 episodios x 10,000 req/ep | IC 95%', 
             fontweight='bold', pad=15)
ax.set_xlabel('Carga de trafego (Erlang)', labelpad=10)
ax.set_ylabel('Probabilidade de Bloqueio na Admissao (Fracao)', labelpad=10)

# Estética geral
ax.grid(True, which="both", axis='y', linestyle=':', color='lightgray', alpha=0.5)
ax.grid(True, which="major", axis='x', linestyle=':', color='lightgray', alpha=0.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_color('lightgray')
ax.spines['left'].set_color('lightgray')

ax.legend(loc='lower right', framealpha=1.0, edgecolor='lightgray')
plt.tight_layout()

# Salvar direto na pasta plot do baseline
output_png = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\plot\pb_ff_4margens_baseline.png"
plt.savefig(output_png, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Gráfico salvo em: {os.path.abspath(output_png)}")
