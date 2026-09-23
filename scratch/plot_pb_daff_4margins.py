import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# Caminho do resumo do DAFF na pasta baseline
path_daff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\daff_08-09-2026_10h40\summary.csv"
df = pd.read_csv(path_daff)

fig, ax = plt.subplots(figsize=(10, 6))

# Configuração de estilo das 4 margens (cores e marcadores baseados na sua imagem)
style_map = {
    0.0: {'color': '#1f77b4', 'marker': 'o', 'label': 'Margem = 0.0 dB'}, # Azul, circulo
    1.0: {'color': '#2ca02c', 'marker': 's', 'label': 'Margem = 1.0 dB'}, # Verde, quadrado
    2.0: {'color': '#ff7f0e', 'marker': '^', 'label': 'Margem = 2.0 dB'}, # Laranja, triangulo
    3.0: {'color': '#d62728', 'marker': 'D', 'label': 'Margem = 3.0 dB'}  # Vermelho, diamante
}

# Parâmetros para IC 95%
n = 10
z = 1.96

margins = [0.0, 1.0, 2.0, 3.0]

for m in margins:
    df_m = df[df['margin'] == m].sort_values('load')
    if df_m.empty: continue
    
    y = df_m['blocking_rate_mean']
    err = z * (df_m['blocking_rate_std'] / np.sqrt(n))
    
    # Prevenir zeros ou negativos na escala logarítmica
    y_plot = np.maximum(y, 1e-6)
    
    # Plotar com barras de erro
    ax.errorbar(df_m['load'], y_plot, yerr=err, 
                label=style_map[m]['label'],
                color=style_map[m]['color'], 
                marker=style_map[m]['marker'], 
                linestyle='-',
                markersize=7, linewidth=2, capsize=4, capthick=1.5)

# Configurações de escala e limites
ax.set_yscale('log')
ax.set_ylim(1e-5, 1e1)
ax.set_xlim(90, 470)

# Linha horizontal de limite 10%
ax.axhline(y=0.1, color='gray', linestyle='--', linewidth=1.2, label=r'Limite $10^{-1}$ (10%)')

# Títulos e labels (replicando o texto exato da sua imagem)
ax.set_title('Probabilidade de Bloqueio na Admissão - DAFF Relaxada (FF_QoT)\nNobel-EU | 10 episodios x 10,000 req/ep | IC 95%', 
             fontweight='bold', pad=15)
ax.set_xlabel('Carga de tráfego (Erlang)', labelpad=10)
ax.set_ylabel('Probabilidade de Bloqueio na Admissão (Fracao)', labelpad=10)

# Grades idênticas
ax.grid(True, which="both", axis='y', linestyle=':', color='lightgray', alpha=0.5)
ax.grid(True, which="major", axis='x', linestyle=':', color='lightgray', alpha=0.5)

# Remover bordas superior e direita
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_color('lightgray')
ax.spines['left'].set_color('lightgray')

# Legenda
ax.legend(loc='lower right', framealpha=1.0, edgecolor='lightgray')

plt.tight_layout()

# Salvar
output_png = "pb_daff_4margens_baseline.png"
plt.savefig(output_png, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Gráfico salvo em: {os.path.abspath(output_png)}")
