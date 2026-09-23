import pandas as pd
import numpy as np

path_ff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\first_fit_09-09-2026_12h40\summary.csv"
path_daff = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results\baseline\daff_08-09-2026_10h40\summary.csv"

df_ff = pd.read_csv(path_ff)
df_daff = pd.read_csv(path_daff)

margins = sorted(df_ff['margin'].unique())

print("### Multiplicador de Redução de Quedas (First Fit / DAFF)\n")

for m in margins:
    df_m_ff = df_ff[df_ff['margin'] == m].sort_values('load').reset_index(drop=True)
    df_m_daff = df_daff[df_daff['margin'] == m].sort_values('load').reset_index(drop=True)
    
    # Calcular quantas "vezes" o FF derruba mais que o DAFF (ou seja, a redução do DAFF)
    # Proteção contra divisão por zero, caso DAFF atinja 0 quedas
    reducao_vezes = np.where(df_m_daff['disrupted_mean'] > 0, 
                             df_m_ff['disrupted_mean'] / df_m_daff['disrupted_mean'], 
                             float('inf'))
    
    res = pd.DataFrame()
    res['Carga (Erlang)'] = df_m_ff['load']
    res['Quedas FF'] = df_m_ff['disrupted_mean'].round(1)
    res['Quedas DAFF'] = df_m_daff['disrupted_mean'].round(1)
    # Formatar para exibição "X vezes"
    res['Redução (Vezes)'] = [f"{x:.1f}x" if x != float('inf') else "Infinito" for x in reducao_vezes]
    
    print(f"**Margem: {m} dB**")
    print(res.to_markdown(index=False))
    print("\n")
