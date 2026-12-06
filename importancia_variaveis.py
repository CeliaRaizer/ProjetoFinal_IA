#descobre quais caracteristicas influenciam as previsões
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import recall_score, make_scorer

# Carregar os dados
dados = pd.read_csv("student-por.csv", sep=";")

# Criar a variável-alvo
dados["resultado"] = (dados["G3"] >= 10).astype(int)

# Cenário com G1 e G2
X = dados.drop(columns=["G1", "G2", "G3", "resultado"])
y = dados["resultado"]

# Separar treinamento e teste
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Identificar variáveis numéricas e categóricas
colunas_numericas = X.select_dtypes(include=["int64", "float64"]).columns
colunas_categoricas = X.select_dtypes(include=["object", "str"]).columns

# Definir pré-processamento
preprocessor = ColumnTransformer(
    transformers=[
        ("numericas", StandardScaler(), colunas_numericas),
        ("categoricas", OneHotEncoder(handle_unknown="ignore"), colunas_categoricas)
    ]
)

# Criar os classificadores
modelos = {
    "Perceptron": Perceptron(random_state=42),
    "MLP": MLPClassifier(
        hidden_layer_sizes=(100,),
        max_iter=1000,
        random_state=42
    )
}

# Avaliar importância das variáveis
for nome, classificador in modelos.items():

    modelo = Pipeline([
        ("preprocessamento", preprocessor),
        ("classificador", classificador)
    ])

    modelo.fit(X_treino, y_treino)

    importancia = permutation_importance(
        modelo,
        X_teste,
        y_teste,
        scoring=make_scorer(recall_score, pos_label=0),
        n_repeats=30,
        random_state=42
    )

    resultado_importancia = pd.DataFrame({
        "Variavel": X.columns,
        "Importancia": importancia.importances_mean
    })

    resultado_importancia = resultado_importancia.sort_values(
        by="Importancia", ascending=False
    )

    print(f"\n=== IMPORTÂNCIA DAS VARIÁVEIS: {nome} ===")
    print(resultado_importancia.to_string(index=False))
