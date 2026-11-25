
import pandas as pd

# Carregar a base de dados
dados = pd.read_csv("student-por.csv", sep=";")

# Criar a variável de resultado
dados["resultado"] = (dados["G3"] >= 10).astype(int)

# Comparar escolaridade da mãe entre aprovados e reprovados
comparacao = pd.crosstab(
    dados["Medu"],
    dados["resultado"],
    normalize="columns"
) * 100

comparacao = comparacao.rename(
    columns={0: "Reprovados", 1: "Aprovados"}
)

print("Escolaridade da mãe (%)")
print(comparacao.round(2))



# Comparar escolaridade do pai entre aprovados e reprovados
comparacao_pai = pd.crosstab(
    dados["Fedu"],
    dados["resultado"],
    normalize="columns"
) * 100

comparacao_pai = comparacao_pai.rename(
    columns={0: "Reprovados", 1: "Aprovados"}
)

print("\nEscolaridade do pai (%)")
print(comparacao_pai.round(2))


# Comparar média de faltas entre aprovados e reprovados
faltas = dados.groupby("resultado")["absences"].agg(
    ["mean", "median", "min", "max"]
)

faltas = faltas.rename(
    index={0: "Reprovados", 1: "Aprovados"}
)

print("\nEstatísticas de faltas")
print(faltas.round(2))


# Comparar reprovações anteriores
reprovacoes = pd.crosstab(
    dados["failures"],
    dados["resultado"],
    normalize="columns"
) * 100

reprovacoes = reprovacoes.rename(
    columns={0: "Reprovados", 1: "Aprovados"}
)

print("\nReprovações anteriores (%)")
print(reprovacoes.round(2))


# Comparar tempo de estudo
tempo_estudo = pd.crosstab(
    dados["studytime"],
    dados["resultado"],
    normalize="columns"
) * 100

tempo_estudo = tempo_estudo.rename(
    columns={0: "Reprovados", 1: "Aprovados"}
)

print("\nTempo semanal de estudo (%)")
print(tempo_estudo.round(2))



# Comparar apoio educacional da família
apoio_familia = pd.crosstab(
    dados["famsup"],
    dados["resultado"],
    normalize="columns"
) * 100

apoio_familia = apoio_familia.rename(
    columns={0: "Reprovados", 1: "Aprovados"}
)

print("\nApoio educacional da família (%)")
print(apoio_familia.round(2))



# Comparar apoio educacional da escola
apoio_escola = pd.crosstab(
    dados["schoolsup"],
    dados["resultado"],
    normalize="columns"
) * 100

apoio_escola = apoio_escola.rename(
    columns={0: "Reprovados", 1: "Aprovados"}
)

print("\nApoio educacional da escola (%)")
print(apoio_escola.round(2))
