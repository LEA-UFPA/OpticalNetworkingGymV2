import pandas as pd
import matplotlib.pyplot as plt
import os

# Caminho para os episódios
data_path = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\first_fit_cpu_1000reqs_11-09-2026_13h40\episodes.csv"

# Ler os dados
df = pd.read_csv(data_path)

# Criar o gráfico de barras
plt.figure(figsize=(8, 6))
barras = plt.bar(df['episode_index'].astype(str), df['blocking_rate'] * 100, color='#1f77b4', edgecolor='black', alpha=0.8)

# Configurações do gráfico
plt.xlabel('Episódio (Seed)', fontsize=12)
plt.ylabel('Probabilidade de Bloqueio (%)', fontsize=12)
plt.title('Probabilidade de Bloqueio - Simulação CPU (1.000 requisições)\nCarga: 200 Erl | Margem: 3.0 dB', fontsize=14)
plt.ylim(0, max(df['blocking_rate'] * 100) * 1.2) # Margem superior
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Adicionar os rótulos de dados (valores) em cima de cada barra
for barra in barras:
    yval = barra.get_height()
    plt.text(barra.get_x() + barra.get_width()/2, yval + 0.1, f'{yval:.2f}%', ha='center', va='bottom', fontweight='bold')

# Salvar
output_png = "pb_1000reqs.png"
plt.savefig(output_png, dpi=300, bbox_inches='tight')
print(f"Gráfico salvo em: {os.path.abspath(output_png)}")
