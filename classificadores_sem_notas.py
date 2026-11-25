
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix

# 1. Carregar a base de dados
dados = pd.read_csv("student-por.csv", sep=";")

# 2. Criar a variável-alvo
# 0 = Reprovado | 1 = Aprovado
dados["resultado"] = (dados["G3"] >= 10).astype(int)

# 3. Separar as variáveis de entrada e saída
# Cenário com G1 e G2
X = dados.drop(columns=["G1", "G2", "G3", "resultado"])
y = dados["resultado"]

# 4. Dividir os dados em treinamento e teste
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 5. Identificar as colunas numéricas e categóricas
colunas_numericas = X.select_dtypes(include=["int64", "float64"]).columns
colunas_categoricas = X.select_dtypes(include=["object", "str"]).columns

# 6. Criar o pré-processamento
def criar_preprocessador():
    return ColumnTransformer(
        transformers=[
            ("numericas", StandardScaler(), colunas_numericas),
            ("categoricas", OneHotEncoder(handle_unknown="ignore"), colunas_categoricas)
        ]
    )

# 7. Implementar o Perceptron
modelo_perceptron = Pipeline([
    ("preprocessamento", criar_preprocessador()),
    ("classificador", Perceptron(random_state=42))
])

# 8. Implementar a MLP
modelo_mlp = Pipeline([
    ("preprocessamento", criar_preprocessador()),
    ("classificador", MLPClassifier(
        hidden_layer_sizes=(100,),
        max_iter=1000,
        random_state=42
    ))
])

# 9. Treinar os modelos
modelo_perceptron.fit(X_treino, y_treino)
modelo_mlp.fit(X_treino, y_treino)

# 10. Realizar as previsões
previsoes_perceptron = modelo_perceptron.predict(X_teste)
previsoes_mlp = modelo_mlp.predict(X_teste)

# 11. Avaliar o Perceptron
print("=== PERCEPTRON ===")
print("Acurácia:", accuracy_score(y_teste, previsoes_perceptron))
print("Recall dos reprovados:", recall_score(
    y_teste, previsoes_perceptron, pos_label=0, zero_division=0
))
print("Matriz de confusão:")
print(confusion_matrix(y_teste, previsoes_perceptron, labels=[0, 1]))

# 12. Avaliar a MLP
print("\n=== MLP ===")
print("Acurácia:", accuracy_score(y_teste, previsoes_mlp))
print("Recall dos reprovados:", recall_score(
    y_teste, previsoes_mlp, pos_label=0, zero_division=0
))
print("Matriz de confusão:")
print(confusion_matrix(y_teste, previsoes_mlp, labels=[0, 1]))
