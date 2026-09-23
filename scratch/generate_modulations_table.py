import pandas as pd
import os

# Caminho do episodes.csv do First Fit
path_ff_episodes = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\first_fit_09-09-2026_12h40\episodes.csv"
df = pd.read_csv(path_ff_episodes)

# Agrupar por margem e carga, calculando a MÉDIA
cols_mod = ['mod_bpsk', 'mod_qpsk', 'mod_8qam', 'mod_16qam', 'mod_32qam', 'mod_64qam']
df_grouped = df.groupby(['margin', 'load'])[cols_mod].mean().round(1).reset_index()

# Adicionar uma coluna de "Total Aceitas" para facilitar a conferência
df_grouped['Total_Aceitas'] = df_grouped[cols_mod].sum(axis=1)

# Renomear colunas para ficar bonito na tabela
df_grouped.columns = ['Margem (dB)', 'Carga (Erlang)', 'BPSK', 'QPSK', '8-QAM', '16-QAM', '32-QAM', '64-QAM', 'Total Aceitas']

# Salvar como CSV na pasta plot
output_csv = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\plot\tabela_modulacoes_ff_baseline.csv"
df_grouped.to_csv(output_csv, index=False)
print(f"Tabela salva em: {os.path.abspath(output_csv)}")

# Imprimir em Markdown para mostrar no chat
print("\n" + df_grouped.to_markdown(index=False))
