import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# Caminhos
path_cpu = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\first_fit_cpu_11-09-2026_12h20\summary.csv"
path_gpu = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\first_fit_jax_11-09-2026_12h20\summary.csv"

df_cpu = pd.read_csv(path_cpu)
df_gpu = pd.read_csv(path_gpu)

# Filtrar apenas a margem 3.0 (que é a única disponível)
df_cpu = df_cpu[df_cpu['margin'] == 3.0].sort_values('load')
df_gpu = df_gpu[df_gpu['margin'] == 3.0].sort_values('load')

fig, ax = plt.subplots(figsize=(10, 6))

# Função para plotar com IC 95%
# n = 5 episodios
n = 5
z = 1.96

def plot_series(ax, df, label, color, marker):
    # Calcular IC 95%
    # O CSV tem blocking_rate_mean e blocking_rate_std
    y = df['blocking_rate_mean']
    err = z * (df['blocking_rate_std'] / np.sqrt(n))
    
    # Para escala logarítmica, evitar valores <= 0
    y = np.maximum(y, 1e-6)
    
    ax.errorbar(df['load'], y, yerr=err, label=label,
                marker=marker, color=color, markersize=8, linewidth=2,
                capsize=4, capthick=1.5)

# Plotando CPU e GPU
plot_series(ax, df_cpu, 'CPU First Fit (Margem = 3.0 dB)', '#d62728', 'D') # Vermelho diamante
plot_series(ax, df_gpu, 'GPU First Fit JAX (Margem = 3.0 dB)', '#1f77b4', 'o') # Azul circulo

# Configurações de estilo (semelhante à imagem fornecida)
ax.set_yscale('log')
ax.set_ylim(1e-5, 1e1)
ax.set_xlim(90, 470)

# Linha horizontal de limite 10%
ax.axhline(y=0.1, color='gray', linestyle='--', linewidth=1, label=r'Limite $10^{-1}$ (10%)')

# Títulos e labels
ax.set_title('Probabilidade de Bloqueio na Admissão - CPU vs GPU\nNobel-EU | 5 episodios x 5.000 req/ep | IC 95%', fontweight='bold', pad=15)
ax.set_xlabel('Carga de tráfego (Erlang)', labelpad=10)
ax.set_ylabel('Probabilidade de Bloqueio na Admissão (Fração)', labelpad=10)

# Grades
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
output_png = "pb_estilo_referencia.png"
plt.savefig(output_png, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Gráfico salvo em: {os.path.abspath(output_png)}")
