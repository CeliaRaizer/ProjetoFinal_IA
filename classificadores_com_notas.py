
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix


# =====================================================
# 1. IMPLEMENTAÇÃO MANUAL DO PERCEPTRON
# =====================================================

class PerceptronManual:

    def __init__(self, taxa_aprendizado=0.01, epocas=100):
        self.taxa_aprendizado = taxa_aprendizado
        self.epocas = epocas

    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)

        # Inicialização dos pesos e do bias
        self.pesos = np.zeros(X.shape[1])
        self.bias = 0.0

        # Processo de treinamento
        for epoca in range(self.epocas):

            erros = 0

            for xi, yi in zip(X, y):

                # Cálculo da soma ponderada
                soma = np.dot(xi, self.pesos) + self.bias

                # Função de ativação degrau
                previsao = 1 if soma >= 0 else 0

                # Cálculo do erro
                erro = yi - previsao

                # Regra de aprendizado:
                # w <- w + η * (y - ŷ) * x
                self.pesos += (
                    self.taxa_aprendizado * erro * xi
                )

                # Atualização do bias
                self.bias += self.taxa_aprendizado * erro

                if erro != 0:
                    erros += 1

            print(f"Época {epoca + 1}: {erros} erros")

            # Interrompe se não houver mais erros
            if erros == 0:
                print("Perceptron convergiu!")
                break

        return self

    def predict(self, X):

        X = np.asarray(X, dtype=float)

        # Cálculo da saída
        soma = np.dot(X, self.pesos) + self.bias

        # Função de ativação
        previsoes = (soma >= 0).astype(int)

        return previsoes


# =====================================================
# 2. CARREGAR A BASE DE DADOS
# =====================================================

dados = pd.read_csv("student-por.csv", sep=";")


# =====================================================
# 3. CRIAR A VARIÁVEL-ALVO
# =====================================================

# 0 = Reprovado
# 1 = Aprovado

dados["resultado"] = (dados["G3"] >= 10).astype(int)


# =====================================================
# 4. SEPARAR AS VARIÁVEIS DE ENTRADA E SAÍDA
# =====================================================

# Retiramos G3 para evitar utilizar a nota final
# na previsão do próprio resultado.

X = dados.drop(columns=["G3", "resultado"])
y = dados["resultado"]


# =====================================================
# 5. DIVIDIR OS DADOS EM TREINAMENTO E TESTE
# =====================================================

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# =====================================================
# 6. IDENTIFICAR COLUNAS NUMÉRICAS E CATEGÓRICAS
# =====================================================

colunas_numericas = X.select_dtypes(
    include=["int64", "float64"]
).columns

colunas_categoricas = X.select_dtypes(
    include=["object", "str"]
).columns


# =====================================================
# 7. CRIAR O PRÉ-PROCESSAMENTO
# =====================================================

def criar_preprocessador():

    return ColumnTransformer(
        transformers=[
            (
                "numericas",
                StandardScaler(),
                colunas_numericas
            ),
            (
                "categoricas",
                OneHotEncoder(handle_unknown="ignore"),
                colunas_categoricas
            )
        ]
    )


# =====================================================
# 8. PRÉ-PROCESSAR OS DADOS
# =====================================================

preprocessador_perceptron = criar_preprocessador()

X_treino_perceptron = preprocessador_perceptron.fit_transform(
    X_treino
)

X_teste_perceptron = preprocessador_perceptron.transform(
    X_teste
)

# Garantir que os dados estejam em formato de matriz NumPy
X_treino_perceptron = np.asarray(X_treino_perceptron)
X_teste_perceptron = np.asarray(X_teste_perceptron)


# =====================================================
# 9. IMPLEMENTAR E TREINAR O PERCEPTRON MANUAL
# =====================================================

modelo_perceptron = PerceptronManual(
    taxa_aprendizado=0.01,
    epocas=100
)

print("\n=== TREINAMENTO DO PERCEPTRON MANUAL ===")

modelo_perceptron.fit(
    X_treino_perceptron,
    y_treino
)


# =====================================================
# 10. IMPLEMENTAR A MLP
# =====================================================

modelo_mlp = Pipeline([
    ("preprocessamento", criar_preprocessador()),

    ("classificador", MLPClassifier(
        hidden_layer_sizes=(100,),
        max_iter=1000,
        random_state=42
    ))
])


# =====================================================
# 11. TREINAR A MLP
# =====================================================

print("\n=== TREINAMENTO DA MLP ===")

modelo_mlp.fit(X_treino, y_treino)


# =====================================================
# 12. REALIZAR AS PREVISÕES
# =====================================================

previsoes_perceptron = modelo_perceptron.predict(
    X_teste_perceptron
)

previsoes_mlp = modelo_mlp.predict(X_teste)


# =====================================================
# 13. AVALIAR O PERCEPTRON
# =====================================================

print("\n===================================")
print("          PERCEPTRON MANUAL")
print("===================================")

print(
    "Acurácia:",
    accuracy_score(y_teste, previsoes_perceptron)
)

print(
    "Recall dos reprovados:",
    recall_score(
        y_teste,
        previsoes_perceptron,
        pos_label=0,
        zero_division=0
    )
)

print("Matriz de confusão:")

print(
    confusion_matrix(
        y_teste,
        previsoes_perceptron,
        labels=[0, 1]
    )
)


# =====================================================
# 14. AVALIAR A MLP
# =====================================================

print("\n===================================")
print("                MLP")
print("===================================")

print(
    "Acurácia:",
    accuracy_score(y_teste, previsoes_mlp)
)

print(
    "Recall dos reprovados:",
    recall_score(
        y_teste,
        previsoes_mlp,
        pos_label=0,
        zero_division=0
    )
)

print("Matriz de confusão:")

print(
    confusion_matrix(
        y_teste,
        previsoes_mlp,
        labels=[0, 1]
    )
)
