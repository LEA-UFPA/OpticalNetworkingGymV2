# Simulação First-Fit Legada — Parâmetros e Resultados

**Data e Hora da Conclusão:** 28/07/2026 às 22:10:37 (-03:00)  
**Identificador do Experimento:** `2026-07-28_22h10-legacy_ff_wide_sweep`

Este documento reúne a configuração completa e os resultados consolidados da varredura expandida de simulação executada com a heurística **First-Fit Legada** (`select_masked_first_fit_policy`).

---

## 1. Parâmetros da Simulação

| Parâmetro | Valor | Descrição |
|---|---|---|
| **Data/Hora de Registro** | `28/07/2026 22:10:37` | Timestamp de geração dos resultados |
| **Heurística** | `First-Fit Legada` | Alocação First-Fit tradicional sem QoT-awareness no RCSA |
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
| **Execução** | Multiprocessamento | 8 núcleos de CPU em paralelo (tempo total: ~2min 52s) |

---

## 2. Resultados Consolidados (36 Pontos)

| Carga (Erl) | Margem (dB) | Processados | Aceitos | Servidos | Bloqueio Preventivo | Bloq. Recurso | Bloq. QoT | Conexões Derrubadas | Perda Efetiva (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.0 | 1000 | 1000 | 678 | 0.0000 (0.0%) | 0 | 0 | 322 | **32.20%** |
| 100 | 1.0 | 1000 | 1000 | 887 | 0.0000 (0.0%) | 0 | 0 | 113 | **11.30%** |
| 100 | 2.0 | 1000 | 996 | 946 | 0.0040 (0.4%) | 0 | 0 | 50 | **5.40%** |
| 100 | 3.0 | 1000 | 986 | 958 | 0.0140 (1.4%) | 0 | 0 | 28 | **4.20%** |
| 150 | 0.0 | 1000 | 1000 | 664 | 0.0000 (0.0%) | 0 | 0 | 336 | **33.60%** |
| 150 | 1.0 | 1000 | 995 | 893 | 0.0050 (0.5%) | 0 | 0 | 102 | **10.70%** |
| 150 | 2.0 | 1000 | 984 | 928 | 0.0160 (1.6%) | 0 | 0 | 56 | **7.20%** |
| 150 | 3.0 | 1000 | 973 | 945 | 0.0270 (2.7%) | 0 | 0 | 28 | **5.50%** |
| 200 | 0.0 | 1000 | 996 | 683 | 0.0040 (0.4%) | 0 | 0 | 313 | **31.70%** |
| 200 | 1.0 | 1000 | 984 | 868 | 0.0160 (1.6%) | 0 | 0 | 116 | **13.20%** |
| 200 | 2.0 | 1000 | 966 | 916 | 0.0340 (3.4%) | 0 | 0 | 50 | **8.40%** |
| 200 | 3.0 | 1000 | 954 | 926 | 0.0460 (4.6%) | 0 | 0 | 28 | **7.40%** |
| 250 | 0.0 | 1000 | 994 | 656 | 0.0060 (0.6%) | 0 | 0 | 338 | **34.40%** |
| 250 | 1.0 | 1000 | 973 | 856 | 0.0270 (2.7%) | 0 | 0 | 117 | **14.40%** |
| 250 | 2.0 | 1000 | 951 | 905 | 0.0490 (4.9%) | 0 | 0 | 46 | **9.50%** |
| 250 | 3.0 | 1000 | 926 | 893 | 0.0740 (7.4%) | 0 | 0 | 33 | **10.70%** |
| 300 | 0.0 | 1000 | 985 | 661 | 0.0150 (1.5%) | 0 | 0 | 324 | **33.90%** |
| 300 | 1.0 | 1000 | 948 | 848 | 0.0520 (5.2%) | 0 | 0 | 100 | **15.20%** |
| 300 | 2.0 | 1000 | 936 | 883 | 0.0640 (6.4%) | 0 | 0 | 53 | **11.70%** |
| 300 | 3.0 | 1000 | 912 | 869 | 0.0880 (8.8%) | 0 | 0 | 43 | **13.10%** |
| 350 | 0.0 | 1000 | 981 | 658 | 0.0190 (1.9%) | 0 | 0 | 323 | **34.20%** |
| 350 | 1.0 | 1000 | 937 | 821 | 0.0630 (6.3%) | 0 | 0 | 116 | **17.90%** |
| 350 | 2.0 | 1000 | 911 | 852 | 0.0890 (8.9%) | 0 | 0 | 59 | **14.80%** |
| 350 | 3.0 | 1000 | 882 | 852 | 0.1180 (11.8%) | 0 | 0 | 30 | **14.80%** |
| 400 | 0.0 | 1000 | 965 | 659 | 0.0350 (3.5%) | 0 | 0 | 306 | **34.10%** |
| 400 | 1.0 | 1000 | 926 | 809 | 0.0740 (7.4%) | 0 | 0 | 117 | **19.10%** |
| 400 | 2.0 | 1000 | 899 | 845 | 0.1010 (10.1%) | 0 | 0 | 54 | **15.50%** |
| 400 | 3.0 | 1000 | 874 | 837 | 0.1260 (12.6%) | 0 | 0 | 37 | **16.30%** |
| 450 | 0.0 | 1000 | 954 | 662 | 0.0460 (4.6%) | 0 | 0 | 292 | **33.80%** |
| 450 | 1.0 | 1000 | 904 | 796 | 0.0960 (9.6%) | 0 | 0 | 108 | **20.40%** |
| 450 | 2.0 | 1000 | 882 | 825 | 0.1180 (11.8%) | 0 | 0 | 57 | **17.50%** |
| 450 | 3.0 | 1000 | 853 | 817 | 0.1470 (14.7%) | 0 | 0 | 36 | **18.30%** |
| 500 | 0.0 | 1000 | 949 | 636 | 0.0510 (5.1%) | 0 | 0 | 313 | **36.40%** |
| 500 | 1.0 | 1000 | 894 | 786 | 0.1060 (10.6%) | 0 | 0 | 108 | **21.40%** |
| 500 | 2.0 | 1000 | 861 | 806 | 0.1390 (13.9%) | 0 | 0 | 55 | **19.40%** |
| 500 | 3.0 | 1000 | 841 | 802 | 0.1590 (15.9%) | 0 | 0 | 39 | **19.80%** |

---

## 3. Arquivos Armazenados na Pasta `legacy_ff_wide_sweep`

- **[2026-07-28_22h10-legacy_ff_parametros_e_resultados.md](file:///home/eclipse/Documentos/UFPA/Artigo/ONG/optical-networking-gym/Resultados/Comparação/legacy_ff_wide_sweep/2026-07-28_22h10-legacy_ff_parametros_e_resultados.md)** (este documento)
- **[2026-07-28_22h10-legacy_ff_wide_summary.csv](file:///home/eclipse/Documentos/UFPA/Artigo/ONG/optical-networking-gym/Resultados/Comparação/legacy_ff_wide_sweep/2026-07-28_22h10-legacy_ff_wide_summary.csv)**
- **[2026-07-28_22h10-legacy_ff_wide_episodes.csv](file:///home/eclipse/Documentos/UFPA/Artigo/ONG/optical-networking-gym/Resultados/Comparação/legacy_ff_wide_sweep/2026-07-28_22h10-legacy_ff_wide_episodes.csv)**
