# Simulação DAFF Relaxada — Parâmetros e Resultados

**Data e Hora da Conclusão:** 28/07/2026 às 21:12:35 (-03:00)  
**Identificador do Experimento:** `2026-07-28_21h12-daff_relaxada_wide_sweep`

Este documento reúne a configuração completa e os resultados consolidados da varredura expandida de simulação executada com a heurística **DAFF Relaxada** (`FFQoTA_Otimizada`).

---

## 1. Parâmetros da Simulação

| Parâmetro | Valor | Descrição |
|---|---|---|
| **Data/Hora de Registro** | `28/07/2026 21:12:35` | Timestamp de geração e armazenamento dos resultados |
| **Heurística** | `DAFF Relaxada` (`FFQoTA_Otimizada`) | Alocação de espectro e modulação QoT-aware em 2 estágios com fallback |
| **Topologia de Rede** | `Nobel-EU` | 28 nós, 41 enlaces ópticos bidirecionais |
| **Cargas de Tráfego (Erlangs)** | `[100, 150, 200, 250, 300, 350, 400, 450, 500]` | 9 pontos de carga simulados |
| **Margens de OSNR (dB)** | `[0.0, 1.0, 2.0, 3.0]` | 4 margens de segurança de física |
| **Total de Pontos de Simulação** | `36` | Varredura completa $9 \times 4$ |
| **Tamanho do Episódio** | `1000` | Requisições de serviço por episódio |
| **Tempo Médio de Posse** | `10800.0 s` | 3 horas de tempo médio de conexão |
| **Recursos de Espectro** | `320` slots | Slots de frequência disponíveis por enlace |
| **Caminhos $K$-Shortest** | `K = 3` | Máximo de 3 rotas candidatas por par origem-destino |
| **Potência de Lançamento** | `0.0 dBm` | Potência óptica de transmissão por canal |
| **Formatos de Modulação** | `6` formatos | BPSK, QPSK, 8QAM, 16QAM, 32QAM, 64QAM |
| **Modelo Físico de Ruído** | `ASE + NLI` | Modelo completo incluindo ruído de emissão espontânea e não-linearidades |
| **Disrupções Ativas** | `True` | `measure_disruptions=True` e `drop_on_disruption=True` |
| **Seed** | `10` | Semente determinística de reprodutibilidade |
| **Execução** | Multiprocessamento | 8 núcleos de CPU em paralelo (tempo total: ~2h 48min) |

---

## 2. Resultados Consolidados (36 Pontos)

| Carga (Erl) | Margem (dB) | Processados | Aceitos | Servidos | Bloqueio Preventivo | Bloq. Recurso | Bloq. QoT | Conexões Derrubadas | Perda Efetiva (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.0 | 1000 | 1000 | 851 | 0.0000 (0.0%) | 0 | 0 | 149 | **14.90%** |
| 100 | 1.0 | 1000 | 1000 | 994 | 0.0000 (0.0%) | 0 | 0 | 6 | **0.60%** |
| 100 | 2.0 | 1000 | 998 | 996 | 0.0020 (0.2%) | 0 | 0 | 2 | **0.40%** |
| 100 | 3.0 | 1000 | 986 | 984 | 0.0140 (1.4%) | 0 | 0 | 2 | **1.60%** |
| 150 | 0.0 | 1000 | 1000 | 832 | 0.0000 (0.0%) | 0 | 0 | 168 | **16.80%** |
| 150 | 1.0 | 1000 | 994 | 982 | 0.0060 (0.6%) | 0 | 0 | 12 | **1.80%** |
| 150 | 2.0 | 1000 | 977 | 977 | 0.0230 (2.3%) | 0 | 0 | 0 | **2.30%** |
| 150 | 3.0 | 1000 | 967 | 966 | 0.0330 (3.3%) | 0 | 0 | 1 | **3.40%** |
| 200 | 0.0 | 1000 | 997 | 827 | 0.0030 (0.3%) | 0 | 0 | 170 | **17.30%** |
| 200 | 1.0 | 1000 | 977 | 963 | 0.0230 (2.3%) | 0 | 0 | 14 | **3.70%** |
| 200 | 2.0 | 1000 | 960 | 957 | 0.0400 (4.0%) | 0 | 0 | 3 | **4.30%** |
| 200 | 3.0 | 1000 | 945 | 945 | 0.0550 (5.5%) | 0 | 0 | 0 | **5.50%** |
| 250 | 0.0 | 1000 | 990 | 802 | 0.0100 (1.0%) | 0 | 0 | 188 | **19.80%** |
| 250 | 1.0 | 1000 | 959 | 941 | 0.0410 (4.1%) | 0 | 0 | 18 | **5.90%** |
| 250 | 2.0 | 1000 | 943 | 941 | 0.0570 (5.7%) | 0 | 0 | 2 | **5.90%** |
| 250 | 3.0 | 1000 | 918 | 917 | 0.0820 (8.2%) | 0 | 0 | 1 | **8.30%** |
| 300 | 0.0 | 1000 | 977 | 788 | 0.0230 (2.3%) | 0 | 0 | 189 | **21.20%** |
| 300 | 1.0 | 1000 | 946 | 928 | 0.0540 (5.4%) | 0 | 0 | 18 | **7.20%** |
| 300 | 2.0 | 1000 | 923 | 919 | 0.0770 (7.7%) | 0 | 0 | 4 | **8.10%** |
| 300 | 3.0 | 1000 | 905 | 899 | 0.0950 (9.5%) | 0 | 0 | 6 | **10.10%** |
| 350 | 0.0 | 1000 | 965 | 774 | 0.0350 (3.5%) | 0 | 0 | 191 | **22.60%** |
| 350 | 1.0 | 1000 | 919 | 903 | 0.0810 (8.1%) | 0 | 0 | 16 | **9.70%** |
| 350 | 2.0 | 1000 | 911 | 901 | 0.0890 (8.9%) | 0 | 0 | 10 | **9.90%** |
| 350 | 3.0 | 1000 | 878 | 873 | 0.1220 (12.2%) | 0 | 0 | 5 | **12.70%** |
| 400 | 0.0 | 1000 | 939 | 772 | 0.0610 (6.1%) | 0 | 0 | 167 | **22.80%** |
| 400 | 1.0 | 1000 | 908 | 888 | 0.0920 (9.2%) | 0 | 0 | 20 | **11.20%** |
| 400 | 2.0 | 1000 | 881 | 873 | 0.1190 (11.9%) | 0 | 0 | 8 | **12.70%** |
| 400 | 3.0 | 1000 | 871 | 866 | 0.1290 (12.9%) | 0 | 0 | 5 | **13.40%** |
| 450 | 0.0 | 1000 | 930 | 748 | 0.0700 (7.0%) | 0 | 0 | 182 | **25.20%** |
| 450 | 1.0 | 1000 | 885 | 856 | 0.1150 (11.5%) | 0 | 0 | 29 | **14.40%** |
| 450 | 2.0 | 1000 | 870 | 860 | 0.1300 (13.0%) | 0 | 0 | 10 | **14.00%** |
| 450 | 3.0 | 1000 | 850 | 842 | 0.1500 (15.0%) | 0 | 0 | 8 | **15.80%** |
| 500 | 0.0 | 1000 | 912 | 734 | 0.0880 (8.8%) | 0 | 0 | 178 | **26.60%** |
| 500 | 1.0 | 1000 | 876 | 850 | 0.1240 (12.4%) | 0 | 0 | 26 | **15.00%** |
| 500 | 2.0 | 1000 | 859 | 847 | 0.1410 (14.1%) | 0 | 0 | 12 | **15.30%** |
| 500 | 3.0 | 1000 | 835 | 828 | 0.1650 (16.5%) | 0 | 0 | 7 | **17.20%** |

---

## 3. Arquivos Armazenados na Pasta `Resultados` com Timestamp (`2026-07-28_21h12`)

- **[2026-07-28_21h12-daff_relaxada_parametros_e_resultados.md](file:///home/eclipse/Documentos/UFPA/Artigo/ONG/optical-networking-gym/examples/LAOP2026/Resultados/2026-07-28_21h12-daff_relaxada_parametros_e_resultados.md)** (este relatório)
- **[2026-07-28_21h12-daff_relaxada_wide_summary.csv](file:///home/eclipse/Documentos/UFPA/Artigo/ONG/optical-networking-gym/examples/LAOP2026/Resultados/2026-07-28_21h12-daff_relaxada_wide_summary.csv)**
- **[2026-07-28_21h12-daff_relaxada_wide_episodes.csv](file:///home/eclipse/Documentos/UFPA/Artigo/ONG/optical-networking-gym/examples/LAOP2026/Resultados/2026-07-28_21h12-daff_relaxada_wide_episodes.csv)**
- **[2026-07-28_21h12-daff_relaxada_painel_principal.png](file:///home/eclipse/Documentos/UFPA/Artigo/ONG/optical-networking-gym/examples/LAOP2026/Resultados/2026-07-28_21h12-daff_relaxada_painel_principal.png)**
- **[2026-07-28_21h12-daff_relaxada_heatmap_perda_efetiva.png](file:///home/eclipse/Documentos/UFPA/Artigo/ONG/optical-networking-gym/examples/LAOP2026/Resultados/2026-07-28_21h12-daff_relaxada_heatmap_perda_efetiva.png)**
- **[2026-07-28_21h12-daff_relaxada_curvas_por_margem.png](file:///home/eclipse/Documentos/UFPA/Artigo/ONG/optical-networking-gym/examples/LAOP2026/Resultados/2026-07-28_21h12-daff_relaxada_curvas_por_margem.png)**
