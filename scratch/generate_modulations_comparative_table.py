import pandas as pd
import os

# Caminhos
path_ff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\first_fit_09-09-2026_12h40\episodes.csv"
path_daff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\daff_16-09-2026_13h20\episodes.csv"

df_ff = pd.read_csv(path_ff)
df_daff = pd.read_csv(path_daff)

cols_mod = ['mod_bpsk', 'mod_qpsk', 'mod_8qam', 'mod_16qam', 'mod_32qam', 'mod_64qam']

# Agrupar e calcular a média
grouped_ff = df_ff.groupby(['margin', 'load'])[cols_mod].mean().round(1).reset_index()
grouped_daff = df_daff.groupby(['margin', 'load'])[cols_mod].mean().round(1).reset_index()

# Adicionar a coluna identificadora
grouped_ff['Política'] = 'First Fit'
grouped_daff['Política'] = 'DAFF'

# Juntar e ordenar para ficarem lado a lado
df_concat = pd.concat([grouped_ff, grouped_daff])
df_concat = df_concat.sort_values(by=['margin', 'load', 'Política']).reset_index(drop=True)

# Calcular o total
df_concat['Total_Aceitas'] = df_concat[cols_mod].sum(axis=1)

# Reorganizar as colunas
cols_order = ['margin', 'load', 'Política', 'mod_bpsk', 'mod_qpsk', 'mod_8qam', 'mod_16qam', 'mod_32qam', 'mod_64qam', 'Total_Aceitas']
df_final = df_concat[cols_order]

df_final.columns = ['Margem (dB)', 'Carga (Erlang)', 'Política', 'BPSK', 'QPSK', '8-QAM', '16-QAM', '32-QAM', '64-QAM', 'Total Aceitas']

# Salvar CSV
output_csv = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\plot\tabela_comparativa_modulacoes_baseline.csv"
df_final.to_csv(output_csv, index=False)

print(f"Tabela salva em: {os.path.abspath(output_csv)}\n")
print(df_final.to_markdown(index=False))
