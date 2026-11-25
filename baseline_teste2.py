import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix
from sklearn.model_selection import train_test_split

# Carregar a base de dados
dados = pd.read_csv("student-por.csv", sep=";")

# Criar a variável de classificação
# 0 = Reprovado | 1 = Aprovado
dados["resultado"] = (dados["G3"] >= 10).astype(int)

# Separar variáveis de entrada e variável-alvo
X = dados.drop(columns=["G1", "G2", "G3", "resultado"])
y = dados["resultado"]

# Dividir os dados em treinamento e teste
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Criar e treinar o baseline
modelo = DummyClassifier(strategy="most_frequent")
modelo.fit(X_treino, y_treino)

# Realizar previsões
previsoes = modelo.predict(X_teste)

# Avaliar os resultados
acuracia = accuracy_score(y_teste, previsoes)
recall = recall_score(y_teste, previsoes, pos_label=0)
matriz = confusion_matrix(y_teste, previsoes)

print("Acurácia:", acuracia)
print("Recall dos reprovados:", recall)
print("Matriz de confusão:")
print(matriz)
