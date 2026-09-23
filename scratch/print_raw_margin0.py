import pandas as pd
import numpy as np

path_ff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\first_fit_09-09-2026_12h40\summary.csv"
path_daff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\daff_08-09-2026_10h40\summary.csv"

df_ff = pd.read_csv(path_ff)
df_daff = pd.read_csv(path_daff)

# Filtrar apenas a margem 0.0
df_m_ff = df_ff[df_ff['margin'] == 0.0].sort_values('load').reset_index(drop=True)
df_m_daff = df_daff[df_daff['margin'] == 0.0].sort_values('load').reset_index(drop=True)

# Montar um DataFrame bonitinho
res = pd.DataFrame()
res['Carga (Erlang)'] = df_m_ff['load']
res['Quedas First Fit'] = df_m_ff['disrupted_mean'].round(1)
res['Quedas DAFF'] = df_m_daff['disrupted_mean'].round(1)
res['Conexões Salvas (Bruto)'] = (df_m_ff['disrupted_mean'] - df_m_daff['disrupted_mean']).round(1)
res['Ganho (%)'] = (((df_m_ff['disrupted_mean'] - df_m_daff['disrupted_mean']) / df_m_ff['disrupted_mean']) * 100).round(2)

print("\n" + res.to_markdown(index=False))
