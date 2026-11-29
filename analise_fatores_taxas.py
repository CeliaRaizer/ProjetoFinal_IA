"""
Análise descritiva dos fatores associados à reprovação (base student-por.csv).

Complementa o analise_fatores.py: em vez do PERFIL dos reprovados (quantos % dos reprovados
têm cada característica), calcula a TAXA DE REPROVAÇÃO DENTRO DE CADA GRUPO, que responde
diretamente à pergunta "qual a chance de reprovar neste grupo?".

Para cada fator também calcula:
  - teste qui-quadrado de independência entre o fator e o resultado (p-valor);
  - V de Cramér (0 = nenhuma associação; 1 = associação perfeita), que mede a FORÇA.
Para as faltas (absences, 24 valores diferentes) usa o teste de Mann-Whitney.

Associação não é causa: os números mostram com o que a reprovação anda junto, não o que a provoca.

Executar na pasta do projeto:   python analise_fatores_taxas.py
Gera:  resultados/fatores_taxas_por_grupo.csv  e  resultados/fatores_associacao.csv
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu

os.makedirs("resultados", exist_ok=True)

dados = pd.read_csv("student-por.csv", sep=";")
dados["resultado"] = (dados["G3"] >= 10).astype(int)       # 0 = reprovado | 1 = aprovado
taxa_geral = 100 * (dados["resultado"] == 0).mean()
print(f"{len(dados)} estudantes | reprovados: {(dados.resultado == 0).sum()} ({taxa_geral:.1f}%)")

# fatores pedidos no projeto (pessoais, familiares e acadêmicos) + os de maior associação
FATORES = ["failures", "higher", "school", "studytime", "Medu", "Fedu", "famsup", "schoolsup"]


def associacao(coluna):
    tabela = pd.crosstab(dados[coluna], dados["resultado"])
    qui2, p, _, _ = chi2_contingency(tabela)
    n = tabela.values.sum()
    v = np.sqrt(qui2 / (n * (min(tabela.shape) - 1)))
    return p, v


# 1) taxa de reprovação por grupo
linhas = []
for f in FATORES:
    g = dados.groupby(f)["resultado"].agg(n="size", pct_reprovados=lambda s: 100 * (1 - s.mean()))
    for valor, r in g.iterrows():
        linhas.append({"fator": f, "grupo": valor, "n": int(r["n"]),
                       "pct_reprovados": round(r["pct_reprovados"], 1)})
taxas = pd.DataFrame(linhas)
taxas.to_csv("resultados/fatores_taxas_por_grupo.csv", index=False)

# 2) força e significância da associação (todas as 30 variáveis, para ver o ranking completo)
linhas = []
for c in dados.columns:
    if c in ("G3", "resultado", "absences"):
        continue
    p, v = associacao(c)
    linhas.append({"fator": c, "p_qui2": p, "V_cramer": round(v, 3)})
assoc = pd.DataFrame(linhas).sort_values("V_cramer", ascending=False)

# faltas: teste de Mann-Whitney entre reprovados e aprovados
f0 = dados.loc[dados.resultado == 0, "absences"]
f1 = dados.loc[dados.resultado == 1, "absences"]
p_falt = mannwhitneyu(f0, f1).pvalue
assoc = pd.concat([assoc, pd.DataFrame([{"fator": "absences (Mann-Whitney)", "p_qui2": p_falt,
                                         "V_cramer": np.nan}])], ignore_index=True)
assoc.to_csv("resultados/fatores_associacao.csv", index=False)

print("\nTaxa de reprovação por grupo (%):")
print(taxas.to_string(index=False))
print(f"\nFaltas: média reprovados = {f0.mean():.2f}, aprovados = {f1.mean():.2f}; "
      f"medianas = {f0.median()} e {f1.median()}; Mann-Whitney p = {p_falt:.3f}")
print("\nForça da associação (V de Cramér) e p-valor do qui-quadrado:")
print(assoc.head(12).to_string(index=False))
limite = 0.05 / 30
print(f"\nCom 30 testes, o limite corrigido (Bonferroni) é p < {limite:.4f}.")
