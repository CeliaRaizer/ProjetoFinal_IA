"""
Projeto Final de IA (CCC0736) - Previsão do risco de reprovação (base student-por.csv)

Este script reúne TODOS os experimentos do relatório:
  E1  Comparação na divisão oficial (random_state=42), nos dois cenários
  E2  Repetição com 30 divisões diferentes (sementes 0 a 29)
  E3  Arquiteturas da MLP escolhidas pela VALIDAÇÃO (treino/validação/teste)
  E4  Variação do número de épocas do Perceptron próprio
  E5  Efeito de balancear as classes (apenas no treino)
  E6  Importância das variáveis por permutação, média de 20 divisões
  E7  Curvas de aprendizado (MLP: erro por época; Perceptron: erros por época)
  E8  Baseline adicional: regra de limiar em um único atributo (sem treino)
  E9  Onde o modelo erra: recall por subgrupo (com e sem reprovação anterior)

Cenário 1 = sem G1 e G2   |   Cenário 2 = com G1 e G2
Classe 0 = reprovado (G3 < 10)  |  Classe 1 = aprovado (G3 >= 10)

Como executar (na pasta do projeto, com o .venv ativo):
    python experimentos.py
Os resultados (.csv, .json e .png) são gravados na pasta "resultados".
"""

import json
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Perceptron as PerceptronSklearn
from sklearn.metrics import (accuracy_score, confusion_matrix, log_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

PASTA = "resultados"
os.makedirs(PASTA, exist_ok=True)
SEMENTES = list(range(30))          # 30 divisões para E2, E3, E4, E5
SEMENTES_PERM = list(range(20))     # 20 divisões para E6 (mais caro)
SEMENTE_OFICIAL = 42                # a mesma usada nos scripts anteriores
CENARIOS = {"sem_notas": False, "com_notas": True}


# ----------------------------------------------------------------------------
# 1. Dados e pré-processamento
# ----------------------------------------------------------------------------
def carregar():
    dados = pd.read_csv("student-por.csv", sep=";")
    dados["resultado"] = (dados["G3"] >= 10).astype(int)
    return dados


def separar_xy(dados, com_notas):
    """G3 só serve para criar o alvo. G1 e G2 entram apenas no cenário 2."""
    remover = ["G3", "resultado"] + ([] if com_notas else ["G1", "G2"])
    return dados.drop(columns=remover), dados["resultado"].to_numpy()


def novo_preprocessador(X):
    """Numéricas padronizadas + categóricas em one-hot. Sempre ajustado SÓ no treino."""
    numericas = X.select_dtypes(include="number").columns
    categoricas = X.select_dtypes(exclude="number").columns
    return ColumnTransformer(
        [("num", StandardScaler(), numericas),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categoricas)],
        sparse_threshold=0,
    )


# ----------------------------------------------------------------------------
# 2. Perceptron implementado pela equipe (regra: w <- w + eta*(y - y_hat)*x)
# ----------------------------------------------------------------------------
class PerceptronProprio:
    """Perceptron de uma camada, treinado exemplo a exemplo (aprendizado on-line).

    y_hat = 1 se (w . x + b) >= 0, senão 0.
    Se y_hat errou: w <- w + eta * (y - y_hat) * x   e   b <- b + eta * (y - y_hat)
    Os pesos começam em zero. Cada época embaralha a ordem dos exemplos.
    """

    def __init__(self, eta=0.1, epocas=50, semente=0):
        self.eta = eta
        self.epocas = epocas
        self.semente = semente

    def fit(self, X, y):
        rng = np.random.default_rng(self.semente)
        n, d = X.shape
        self.w = np.zeros(d)
        self.b = 0.0
        self.erros_por_epoca = []
        for _ in range(self.epocas):
            erros = 0
            for i in rng.permutation(n):
                y_hat = 1 if X[i] @ self.w + self.b >= 0 else 0
                erro = y[i] - y_hat
                if erro != 0:
                    self.w += self.eta * erro * X[i]
                    self.b += self.eta * erro
                    erros += 1
            self.erros_por_epoca.append(erros)
            if erros == 0:          # convergiu: todos os exemplos de treino corretos
                break
        return self

    def decision_function(self, X):
        return X @ self.w + self.b

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)


# Teste rápido da regra (como os assert dos notebooks do laboratório):
# a porta AND é linearmente separável, então o Perceptron tem que acertar tudo.
_Xa = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
_ya = np.array([0, 0, 0, 1])
assert (PerceptronProprio(eta=0.1, epocas=50).fit(_Xa, _ya).predict(_Xa) == _ya).all()


# ----------------------------------------------------------------------------
# 3. Métricas e utilidades
# ----------------------------------------------------------------------------
def metricas(y_real, y_prev):
    mc = confusion_matrix(y_real, y_prev, labels=[0, 1])
    return {
        "acuracia": accuracy_score(y_real, y_prev),
        "recall_reprov": recall_score(y_real, y_prev, pos_label=0, zero_division=0),
        "precisao_reprov": precision_score(y_real, y_prev, pos_label=0, zero_division=0),
        "vp": int(mc[0, 0]), "fn": int(mc[0, 1]), "fp": int(mc[1, 0]), "vn": int(mc[1, 1]),
    }


def balancear_treino(Xt, yt, semente):
    """Oversampling: repete reprovados (classe 0) do TREINO até igualar a classe 1."""
    rng = np.random.default_rng(semente)
    idx0 = np.where(yt == 0)[0]
    idx1 = np.where(yt == 1)[0]
    extra = rng.choice(idx0, size=len(idx1) - len(idx0), replace=True)
    idx = np.concatenate([np.arange(len(yt)), extra])
    return Xt[idx], yt[idx]


def preparar_divisao(dados, com_notas, semente):
    """Divide 80/20 (estratificado) e aplica o pré-processamento ajustado só no treino."""
    X, y = separar_xy(dados, com_notas)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=semente, stratify=y)
    prep = novo_preprocessador(X)
    Xt = prep.fit_transform(X_tr)
    Xe = prep.transform(X_te)
    return X_tr, X_te, y_tr, y_te, prep, Xt, Xe


def novo_mlp(semente, camadas=(100,)):
    return MLPClassifier(hidden_layer_sizes=camadas, max_iter=1000, random_state=semente)


def resumo(df, colunas, por):
    """média, desvio, mínimo e máximo por grupo."""
    return df.groupby(por)[colunas].agg(["mean", "std", "min", "max"]).round(4)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# E1 - divisão oficial (seed 42): baseline, Perceptron sklearn (só para conferir),
#      Perceptron próprio e MLP. Mesma divisão dos scripts anteriores.
# ----------------------------------------------------------------------------
def e1(dados):
    linhas = []
    for cen, com_notas in CENARIOS.items():
        _, _, y_tr, y_te, _, Xt, Xe = preparar_divisao(dados, com_notas, SEMENTE_OFICIAL)
        modelos = {
            "Baseline (classe majoritária)": DummyClassifier(strategy="most_frequent"),
            "Perceptron (scikit-learn, só conferência)": PerceptronSklearn(random_state=SEMENTE_OFICIAL),
            "Perceptron (implementação própria)": PerceptronProprio(eta=0.1, epocas=50, semente=SEMENTE_OFICIAL),
            "MLP (100 neurônios ocultos)": novo_mlp(SEMENTE_OFICIAL),
        }
        for nome, m in modelos.items():
            m.fit(Xt, y_tr)
            linhas.append({"cenario": cen, "modelo": nome, **metricas(y_te, m.predict(Xe))})
    df = pd.DataFrame(linhas)
    df.to_csv(f"{PASTA}/e1_divisao_oficial.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# E2 - 30 divisões diferentes: o resultado depende da semente?
# ----------------------------------------------------------------------------
def e2(dados):
    linhas = []
    for cen, com_notas in CENARIOS.items():
        for s in SEMENTES:
            _, _, y_tr, y_te, _, Xt, Xe = preparar_divisao(dados, com_notas, s)
            modelos = {
                "Baseline": DummyClassifier(strategy="most_frequent"),
                "Perceptron próprio": PerceptronProprio(eta=0.1, epocas=50, semente=s),
                "MLP (100)": novo_mlp(s),
            }
            for nome, m in modelos.items():
                m.fit(Xt, y_tr)
                linhas.append({"cenario": cen, "semente": s, "modelo": nome,
                               **metricas(y_te, m.predict(Xe))})
        log(f"E2 {cen} ok")
    df = pd.DataFrame(linhas)
    df.to_csv(f"{PASTA}/e2_30_sementes.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# E3 - arquitetura da MLP escolhida pela VALIDAÇÃO (60% treino / 20% validação / 20% teste)
#      Regra de escolha: maior recall dos reprovados na validação; empate -> maior acurácia.
# ----------------------------------------------------------------------------
ARQUITETURAS = {"(5)": (5,), "(20)": (20,), "(100)": (100,), "(50,25)": (50, 25)}


def e3(dados):
    linhas = []
    for cen, com_notas in CENARIOS.items():
        X, y = separar_xy(dados, com_notas)
        for s in SEMENTES:
            X_aux, X_te, y_aux, y_te = train_test_split(
                X, y, test_size=0.20, random_state=s, stratify=y)
            X_tr, X_va, y_tr, y_va = train_test_split(
                X_aux, y_aux, test_size=0.25, random_state=s, stratify=y_aux)
            prep = novo_preprocessador(X)
            Xt = prep.fit_transform(X_tr)
            Xv, Xe = prep.transform(X_va), prep.transform(X_te)
            for nome, camadas in ARQUITETURAS.items():
                m = novo_mlp(s, camadas).fit(Xt, y_tr)
                mv, me = metricas(y_va, m.predict(Xv)), metricas(y_te, m.predict(Xe))
                linhas.append({"cenario": cen, "semente": s, "arquitetura": nome,
                               "val_recall": mv["recall_reprov"], "val_acuracia": mv["acuracia"],
                               "teste_recall": me["recall_reprov"], "teste_acuracia": me["acuracia"]})
        log(f"E3 {cen} ok")
    df = pd.DataFrame(linhas)
    # arquitetura escolhida em cada semente (só olha a validação)
    escolhidas = []
    for (cen, s), g in df.groupby(["cenario", "semente"]):
        g = g.sort_values(["val_recall", "val_acuracia"], ascending=False)
        escolhidas.append({**g.iloc[0].to_dict(), "escolhida": True})
    esc = pd.DataFrame(escolhidas)
    df.to_csv(f"{PASTA}/e3_arquiteturas_mlp.csv", index=False)
    esc.to_csv(f"{PASTA}/e3_arquitetura_escolhida.csv", index=False)
    return df, esc


# ----------------------------------------------------------------------------
# E4 - épocas do Perceptron próprio (eta fixo: com pesos iniciais nulos, eta só muda a
#      escala dos pesos; vamos conferir isso também)
# ----------------------------------------------------------------------------
def e4(dados):
    linhas = []
    for cen, com_notas in CENARIOS.items():
        for s in SEMENTES:
            _, _, y_tr, y_te, _, Xt, Xe = preparar_divisao(dados, com_notas, s)
            for ep in [1, 5, 20, 50, 200]:
                m = PerceptronProprio(eta=0.1, epocas=ep, semente=s).fit(Xt, y_tr)
                linhas.append({"cenario": cen, "semente": s, "epocas": ep,
                               "erros_ultima_epoca": m.erros_por_epoca[-1],
                               **metricas(y_te, m.predict(Xe))})
        log(f"E4 {cen} ok")
    df = pd.DataFrame(linhas)
    df.to_csv(f"{PASTA}/e4_epocas_perceptron.csv", index=False)

    # conferência do eta (divisão oficial)
    conf = []
    for cen, com_notas in CENARIOS.items():
        _, _, y_tr, y_te, _, Xt, Xe = preparar_divisao(dados, com_notas, SEMENTE_OFICIAL)
        prev = {eta: PerceptronProprio(eta=eta, epocas=50, semente=SEMENTE_OFICIAL).fit(Xt, y_tr).predict(Xe)
                for eta in [0.01, 0.1, 1.0]}
        conf.append({"cenario": cen,
                     "previsoes_iguais_para_eta_0.01_0.1_1": bool(
                         (prev[0.01] == prev[0.1]).all() and (prev[0.1] == prev[1.0]).all())})
    pd.DataFrame(conf).to_csv(f"{PASTA}/e4_conferencia_eta.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# E5 - balanceamento das classes só no treino (oversampling dos reprovados)
# ----------------------------------------------------------------------------
def e5(dados):
    linhas = []
    for cen, com_notas in CENARIOS.items():
        for s in SEMENTES:
            _, _, y_tr, y_te, _, Xt, Xe = preparar_divisao(dados, com_notas, s)
            Xb, yb = balancear_treino(Xt, y_tr, s)
            for balanceado, (XT, yT) in {"não": (Xt, y_tr), "sim": (Xb, yb)}.items():
                for nome, m in {"Perceptron próprio": PerceptronProprio(0.1, 50, s),
                                "MLP (100)": novo_mlp(s)}.items():
                    m.fit(XT, yT)
                    linhas.append({"cenario": cen, "semente": s, "modelo": nome,
                                   "balanceado": balanceado, **metricas(y_te, m.predict(Xe))})
        log(f"E5 {cen} ok")
    df = pd.DataFrame(linhas)
    df.to_csv(f"{PASTA}/e5_balanceamento.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# E6 - importância por permutação (média de 20 divisões)
#      Embaralha UMA variável original do conjunto de teste e mede quanto o desempenho cai.
#      Medimos a queda do recall dos reprovados (a métrica do projeto) e da AUC (mais estável).
# ----------------------------------------------------------------------------
def pontuacao(modelo, Xe_mat):
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(Xe_mat)[:, 1]
    return modelo.decision_function(Xe_mat)


def e6(dados, n_rep=5):
    linhas = []
    for cen, com_notas in CENARIOS.items():
        for s in SEMENTES_PERM:
            X_tr, X_te, y_tr, y_te, prep, Xt, Xe = preparar_divisao(dados, com_notas, s)
            modelos = {"Perceptron próprio": PerceptronProprio(0.1, 50, s).fit(Xt, y_tr),
                       "MLP (100)": novo_mlp(s).fit(Xt, y_tr)}
            rng = np.random.default_rng(s)
            for nome, m in modelos.items():
                base_rec = recall_score(y_te, m.predict(Xe), pos_label=0, zero_division=0)
                base_auc = roc_auc_score(y_te, pontuacao(m, Xe))
                for col in X_te.columns:
                    queda_rec, queda_auc = [], []
                    for _ in range(n_rep):
                        Xp = X_te.copy()
                        Xp[col] = rng.permutation(Xp[col].to_numpy())
                        Xm = prep.transform(Xp)
                        queda_rec.append(base_rec - recall_score(y_te, m.predict(Xm), pos_label=0, zero_division=0))
                        queda_auc.append(base_auc - roc_auc_score(y_te, pontuacao(m, Xm)))
                    linhas.append({"cenario": cen, "semente": s, "modelo": nome, "variavel": col,
                                   "queda_recall": np.mean(queda_rec), "queda_auc": np.mean(queda_auc)})
        log(f"E6 {cen} ok")
    df = pd.DataFrame(linhas)
    df.to_csv(f"{PASTA}/e6_permutacao_bruto.csv", index=False)
    agg = (df.groupby(["cenario", "modelo", "variavel"])
             .agg(queda_auc_media=("queda_auc", "mean"),
                  queda_recall_media=("queda_recall", "mean"),
                  pct_divisoes_auc_positiva=("queda_auc", lambda v: 100 * (v > 0).mean()))
             .reset_index().round(4))
    agg.to_csv(f"{PASTA}/e6_permutacao_resumo.csv", index=False)
    return agg


# ----------------------------------------------------------------------------
# E7 - curvas de aprendizado (divisão oficial)
# ----------------------------------------------------------------------------
def e7(dados):
    curvas, erros = {}, {}
    for cen, com_notas in CENARIOS.items():
        X, y = separar_xy(dados, com_notas)
        X_aux, X_te, y_aux, y_te = train_test_split(
            X, y, test_size=0.20, random_state=SEMENTE_OFICIAL, stratify=y)
        X_tr, X_va, y_tr, y_va = train_test_split(
            X_aux, y_aux, test_size=0.25, random_state=SEMENTE_OFICIAL, stratify=y_aux)
        prep = novo_preprocessador(X)
        Xt = prep.fit_transform(X_tr)
        Xv = prep.transform(X_va)
        mlp = MLPClassifier(hidden_layer_sizes=(100,), random_state=SEMENTE_OFICIAL)
        perda_tr, perda_va = [], []
        for _ in range(300):
            mlp.partial_fit(Xt, y_tr, classes=[0, 1])
            perda_tr.append(log_loss(y_tr, mlp.predict_proba(Xt)))
            perda_va.append(log_loss(y_va, mlp.predict_proba(Xv)))
        curvas[cen] = (perda_tr, perda_va)
        # Perceptron próprio: erros de treino por época (treinando em treino+validação = 80%)
        _, _, y_t80, _, _, Xt80, _ = preparar_divisao(dados, com_notas, SEMENTE_OFICIAL)
        p = PerceptronProprio(0.1, 200, SEMENTE_OFICIAL)
        p.erros_por_epoca = []
        p.fit(Xt80, y_t80)
        erros[cen] = p.erros_por_epoca
    json.dump({"mlp": curvas, "perceptron": erros}, open(f"{PASTA}/e7_curvas.json", "w"))
    return curvas, erros


# ----------------------------------------------------------------------------
# E8 - baseline "regra de limiar em um único atributo" (não treina nada)
#      Cenário 1: failures >= 1  -> reprovado      Cenário 2: G2 < 10 -> reprovado
#      (10 é a própria nota mínima de aprovação, então a regra não foi ajustada aos dados)
# ----------------------------------------------------------------------------
REGRAS = {
    "sem_notas": ("failures >= 1 => reprovado", lambda X: (X["failures"] >= 1).to_numpy()),
    "com_notas": ("G2 < 10 => reprovado", lambda X: (X["G2"] < 10).to_numpy()),
}


def e8(dados):
    linhas = []
    for cen, com_notas in CENARIOS.items():
        nome, regra = REGRAS[cen]
        X, y = separar_xy(dados, com_notas)
        for s in SEMENTES + [SEMENTE_OFICIAL]:
            _, X_te, _, y_te = train_test_split(X, y, test_size=0.20, random_state=s, stratify=y)
            prev = np.where(regra(X_te), 0, 1)
            linhas.append({"cenario": cen, "semente": s, "regra": nome, **metricas(y_te, prev)})
    df = pd.DataFrame(linhas)
    df.to_csv(f"{PASTA}/e8_regra_limiar.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# E9 - onde o modelo erra (Cenário 1, sem G1 e G2): dos reprovados dos 30 conjuntos de teste,
#      quantos foram identificados entre os que TÊM e os que NÃO TÊM reprovação anterior?
# ----------------------------------------------------------------------------
def e9(dados):
    linhas = []
    for nome in ["Perceptron próprio", "MLP (100)"]:
        tot = {"sem reprovação anterior": [0, 0], "com reprovação anterior": [0, 0]}
        for s in SEMENTES:
            _, X_te, y_tr, y_te, _, Xt, Xe = preparar_divisao(dados, False, s)
            m = PerceptronProprio(0.1, 50, s) if nome.startswith("Perc") else novo_mlp(s)
            m.fit(Xt, y_tr)
            prev = m.predict(Xe)
            reprov = (y_te == 0)
            sem = (X_te["failures"].to_numpy() == 0)
            for grupo, mask in [("sem reprovação anterior", sem), ("com reprovação anterior", ~sem)]:
                tot[grupo][0] += int((reprov & mask).sum())
                tot[grupo][1] += int((reprov & mask & (prev == 0)).sum())
        for grupo, (n, ok) in tot.items():
            linhas.append({"modelo": nome, "grupo": grupo, "reprovados_nos_testes": n,
                           "identificados": ok, "recall": round(ok / n, 4)})
    df = pd.DataFrame(linhas)
    df.to_csv(f"{PASTA}/e9_subgrupos.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# Gráficos (fundo branco)
# ----------------------------------------------------------------------------
TITULO = {"sem_notas": "Cenário 1 – sem G1 e G2", "com_notas": "Cenário 2 – com G1 e G2"}


def grafico_recall(df2, df8):
    """Caixas do recall dos reprovados nas 30 divisões, incluindo a regra de limiar."""
    regra = df8[df8.semente != SEMENTE_OFICIAL].copy()
    regra["modelo"] = "Regra de limiar"
    base = pd.concat([df2[["cenario", "modelo", "recall_reprov"]],
                      regra[["cenario", "modelo", "recall_reprov"]]])
    ordem = ["Baseline", "Regra de limiar", "Perceptron próprio", "MLP (100)"]
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.2), facecolor="white", sharey=True)
    for ax, cen in zip(eixos, CENARIOS):
        dados = [base[(base.cenario == cen) & (base.modelo == m)]["recall_reprov"] for m in ordem]
        ax.boxplot(dados, tick_labels=["Classe\nmajoritária", "Regra de\nlimiar", "Perceptron\npróprio", "MLP\n(100)"],
                   showmeans=True)
        ax.set_title(TITULO[cen]); ax.set_facecolor("white"); ax.grid(axis="y", alpha=0.3)
    eixos[0].set_ylabel("Recall dos reprovados (30 divisões)")
    fig.tight_layout()
    fig.savefig(f"{PASTA}/fig_recall_30_sementes.png", dpi=150, facecolor="white")
    plt.close(fig)


def grafico_curvas(curvas, erros):
    fig, eixos = plt.subplots(2, 2, figsize=(10, 7), facecolor="white")
    for j, cen in enumerate(CENARIOS):
        tr, va = curvas[cen]
        ax = eixos[0, j]
        ax.plot(range(1, len(tr) + 1), tr, label="treino")
        ax.plot(range(1, len(va) + 1), va, label="validação")
        ax.set_title(f"MLP (100) – {TITULO[cen]}", fontsize=10)
        ax.set_xlabel("época"); ax.set_ylabel("perda (log-loss)")
        ax.legend(); ax.grid(alpha=0.3)
        ax = eixos[1, j]
        ax.plot(range(1, len(erros[cen]) + 1), erros[cen], color="tab:red")
        ax.set_title(f"Perceptron próprio – {TITULO[cen]}", fontsize=10)
        ax.set_xlabel("época"); ax.set_ylabel("exemplos de treino errados")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{PASTA}/fig_curvas_aprendizado.png", dpi=150, facecolor="white")
    plt.close(fig)


def grafico_fatores(dados):
    fig, eixos = plt.subplots(2, 3, figsize=(12, 7), facecolor="white")
    pares = [("failures", "Reprovações anteriores"), ("studytime", "Tempo de estudo (1 a 4)"),
             ("higher", "Quer ensino superior?"), ("school", "Escola"),
             ("Medu", "Escolaridade da mãe (0 a 4)"), ("Fedu", "Escolaridade do pai (0 a 4)")]
    for ax, (col, nome) in zip(eixos.flat, pares):
        t = dados.groupby(col)["resultado"].agg(["size", lambda s: 100 * (1 - s.mean())])
        t.columns = ["n", "pct"]
        ax.bar([str(i) for i in t.index], t["pct"], color="tab:blue")
        for k, (i, r) in enumerate(t.iterrows()):
            ax.text(k, r["pct"] + 1, f"n={int(r['n'])}", ha="center", fontsize=8)
        ax.axhline(100 * (1 - dados["resultado"].mean()), color="gray", ls="--", lw=1)
        ax.set_title(nome, fontsize=10); ax.set_ylabel("% reprovados no grupo")
        ax.set_ylim(0, max(70, t["pct"].max() + 10)); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{PASTA}/fig_taxa_reprovacao_por_fator.png", dpi=150, facecolor="white")
    plt.close(fig)


def grafico_permutacao(agg):
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.5), facecolor="white")
    for ax, modelo in zip(eixos, ["Perceptron próprio", "MLP (100)"]):
        t = (agg[(agg.cenario == "sem_notas") & (agg.modelo == modelo)]
             .sort_values("queda_auc_media", ascending=False).head(8).iloc[::-1])
        ax.barh(t["variavel"], t["queda_auc_media"], color="tab:blue")
        ax.set_title(f"{modelo} – Cenário 1 (sem G1 e G2)", fontsize=10)
        ax.set_xlabel("queda média da AUC ao embaralhar a variável (20 divisões)")
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{PASTA}/fig_importancia_cenario1.png", dpi=150, facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------
def ja_existe(nome):
    return os.path.exists(f"{PASTA}/{nome}")


if __name__ == "__main__":
    t0 = time.time()
    dados = carregar()
    log(f"{dados.shape[0]} estudantes; reprovados: {(dados.resultado == 0).sum()}")

    # Cada experimento grava seu .csv; se ele já existe, é reaproveitado (permite retomar).
    if not ja_existe("e1_divisao_oficial.csv"): e1(dados)
    log("E1 ok")
    d2 = e2(dados) if not ja_existe("e2_30_sementes.csv") else pd.read_csv(f"{PASTA}/e2_30_sementes.csv")
    log("E2 ok")
    if not ja_existe("e3_arquitetura_escolhida.csv"): e3(dados)
    log("E3 ok")
    if not ja_existe("e4_conferencia_eta.csv"): e4(dados)
    log("E4 ok")
    if not ja_existe("e5_balanceamento.csv"): e5(dados)
    log("E5 ok")
    ag = e6(dados) if not ja_existe("e6_permutacao_resumo.csv") else pd.read_csv(f"{PASTA}/e6_permutacao_resumo.csv")
    log("E6 ok")
    if not ja_existe("e7_curvas.json"): e7(dados)
    log("E7 ok")
    if not ja_existe("e8_regra_limiar.csv"): e8(dados)
    log("E8 ok")
    if not ja_existe("e9_subgrupos.csv"): e9(dados)
    log("E9 ok")
    cv = json.load(open(f"{PASTA}/e7_curvas.json"))

    grafico_recall(d2, pd.read_csv(f"{PASTA}/e8_regra_limiar.csv"))
    grafico_curvas(cv["mlp"], cv["perceptron"])
    grafico_fatores(dados)
    grafico_permutacao(ag)
    log(f"Tudo pronto em {time.time() - t0:.0f} s. Veja a pasta '{PASTA}'.")
