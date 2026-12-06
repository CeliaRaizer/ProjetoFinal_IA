
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix


# ============================================================
# PERCEPTRON IMPLEMENTADO PELA EQUIPE
# Regra: w <- w + eta * (y - y_hat) * x
# ============================================================

class PerceptronProprio:

    def __init__(self, eta=0.1, epocas=1000, semente=42):
        self.eta = eta
        self.epocas = epocas
        self.semente = semente

    def fit(self, X, y):

        rng = np.random.default_rng(self.semente)

        n, d = X.shape

        # Inicialização dos pesos e do bias
        self.w = np.zeros(d)
        self.b = 0.0

        # Treinamento
        for epoca in range(self.epocas):

            erros = 0

            # Embaralhar os registros a cada época
            for i in rng.permutation(n):

                # Calcular a saída do Perceptron
                y_hat = 1 if (X[i] @ self.w + self.b) >= 0 else 0

                # Calcular o erro
                erro = y[i] - y_hat

                # Atualizar os pesos pela regra de aprendizado
                self.w += self.eta * erro * X[i]

                # Atualizar o bias
                self.b += self.eta * erro

                if erro != 0:
                    erros += 1

            print(f"Época {epoca + 1}: {erros} erros")

            # Parada antecipada se não houver erros
            if erros == 0:
                print("Perceptron convergiu!")
                break

        return self

    def predict(self, X):

        # Calcular as previsões
        return (
            X @ self.w + self.b >= 0
        ).astype(int)


# ============================================================
# 1. CARREGAR A BASE DE DADOS
# ============================================================

dados = pd.read_csv("student-por.csv", sep=";")


# ============================================================
# 2. CRIAR A VARIÁVEL-ALVO
# ============================================================

# 0 = Reprovado
# 1 = Aprovado

dados["resultado"] = (dados["G3"] >= 10).astype(int)


# ============================================================
# 3. SEPARAR AS VARIÁVEIS DE ENTRADA E SAÍDA
# ============================================================

# Cenário SEM G1 e G2

X = dados.drop(
    columns=["G1", "G2", "G3", "resultado"]
)

y = dados["resultado"]


# ============================================================
# 4. DIVIDIR OS DADOS EM TREINAMENTO E TESTE
# ============================================================

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ============================================================
# 5. IDENTIFICAR COLUNAS NUMÉRICAS E CATEGÓRICAS
# ============================================================

colunas_numericas = X.select_dtypes(
    include=["int64", "float64"]
).columns

colunas_categoricas = X.select_dtypes(
    include=["object"]
).columns


# ============================================================
# 6. CRIAR O PRÉ-PROCESSAMENTO
# ============================================================

preprocessador = ColumnTransformer(
    transformers=[
        (
            "numericas",
            StandardScaler(),
            colunas_numericas
        ),
        (
            "categoricas",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            colunas_categoricas
        )
    ]
)


# ============================================================
# 7. PRÉ-PROCESSAR OS DADOS
# ============================================================

# Ajustar o pré-processamento somente no treinamento
X_treino_proc = preprocessador.fit_transform(X_treino)

# Aplicar a transformação nos dados de teste
X_teste_proc = preprocessador.transform(X_teste)


# Garantir o formato NumPy denso
if hasattr(X_treino_proc, "toarray"):
    X_treino_proc = X_treino_proc.toarray()

if hasattr(X_teste_proc, "toarray"):
    X_teste_proc = X_teste_proc.toarray()

# Converter os dados para float
X_treino_proc = np.asarray(X_treino_proc, dtype=float)
X_teste_proc = np.asarray(X_teste_proc, dtype=float)


# ============================================================
# 8. TREINAR O PERCEPTRON PRÓPRIO
# ============================================================

modelo_perceptron = PerceptronProprio(
    eta=0.1,
    epocas=1000,
    semente=42
)

print("\n=== TREINAMENTO DO PERCEPTRON PRÓPRIO ===")

modelo_perceptron.fit(
    X_treino_proc,
    y_treino.to_numpy()
)


# ============================================================
# 9. TREINAR A MLP
# ============================================================

modelo_mlp = MLPClassifier(
    hidden_layer_sizes=(100,),
    max_iter=1000,
    random_state=42
)

print("\n=== TREINAMENTO DA MLP ===")

modelo_mlp.fit(
    X_treino_proc,
    y_treino
)


# ============================================================
# 10. REALIZAR AS PREVISÕES
# ============================================================

previsoes_perceptron = modelo_perceptron.predict(
    X_teste_proc
)

previsoes_mlp = modelo_mlp.predict(
    X_teste_proc
)


# ============================================================
# 11. AVALIAR O PERCEPTRON
# ============================================================

print("\n===================================")
print("         PERCEPTRON PRÓPRIO")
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


# ============================================================
# 12. AVALIAR A MLP
# ============================================================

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
