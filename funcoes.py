"""Funções usadas no arquivo main.py."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42


def configurar_graficos():
    """Organiza o visual dos gráficos."""
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams["figure.dpi"] = 110


def salvar_figura(nome_arquivo, pasta_saida):
    """Salva o gráfico na pasta escolhida."""
    Path(pasta_saida).mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(Path(pasta_saida) / nome_arquivo, bbox_inches="tight")
    plt.close()


def executar_eda(df, coluna_alvo, pasta_saida):
    """Mostra informações da base e cria os gráficos da EDA."""
    print("\n" + "=" * 70)
    print("FASE 1 - ANÁLISE EXPLORATÓRIA DE DADOS (EDA)")
    print("=" * 70)
    print(f"Tamanho da base: {df.shape[0]:,} linhas e {df.shape[1]} colunas.")
    print("\nTipos de dados:")
    print(df.dtypes)
    print("\nValores nulos por coluna:")
    print(df.isna().sum()[df.isna().sum() > 0].sort_values(ascending=False))
    print("\nLinhas duplicadas:", df.duplicated().sum())
    print("\nSumário estatístico descritivo:")
    print(df.describe(include="all").T)

    configurar_graficos()
    # Gráfico 1: distribuição da renda.
    plt.figure(figsize=(9, 5))
    sns.histplot(data=df, x="person_income", bins=50, kde=True)
    plt.xlim(0, df["person_income"].quantile(0.99))
    plt.title("Distribuição da renda anual (até o percentil 99)")
    salvar_figura("01_histograma_renda.png", pasta_saida)

    # Gráfico 2: quantidade de clientes em cada classe.
    plt.figure(figsize=(7, 5))
    ax = sns.countplot(data=df, x=coluna_alvo)
    plt.title("Distribuição da variável alvo")
    plt.xlabel("loan_status (0 = em dia; 1 = inadimplente)")
    plt.ylabel("Quantidade de clientes")
    for barra in ax.patches:
        ax.annotate(f"{int(barra.get_height()):,}",
                    (barra.get_x() + barra.get_width() / 2, barra.get_height()),
                    ha="center", va="bottom")
    salvar_figura("02_balanceamento_alvo.png", pasta_saida)

    # Gráfico 3: relação entre as colunas numéricas.
    plt.figure(figsize=(11, 8))
    correlacao = df.select_dtypes(include=np.number).corr(method="pearson")
    sns.heatmap(correlacao, cmap="coolwarm", center=0, annot=True, fmt=".2f")
    plt.title("Mapa de calor: correlação de Pearson")
    salvar_figura("03_mapa_correlacao.png", pasta_saida)


def plotar_boxplots(df, colunas, pasta_saida):
    """Cria boxplots para observar valores muito altos ou muito baixos."""
    n_colunas = 3
    n_linhas = int(np.ceil(len(colunas) / n_colunas))
    fig, eixos = plt.subplots(n_linhas, n_colunas, figsize=(14, 4 * n_linhas))
    for eixo, coluna in zip(np.array(eixos).ravel(), colunas):
        sns.boxplot(x=df[coluna], ax=eixo)
        eixo.set_title(f"Boxplot - {coluna}")
    for eixo in np.array(eixos).ravel()[len(colunas):]:
        eixo.set_visible(False)
    salvar_figura("04_boxplots_outliers.png", pasta_saida)


def limites_iqr(df_treino, colunas, multiplicador=1.5):
    """Encontra os limites usados para reduzir valores extremos."""
    limites = {}
    for coluna in colunas:
        q1, q3 = df_treino[coluna].quantile([0.25, 0.75])
        iqr = q3 - q1
        limites[coluna] = (q1 - multiplicador * iqr, q3 + multiplicador * iqr)
    return limites


def aplicar_clipping(df, limites):
    """Ajusta valores extremos sem apagar linhas da base."""
    resultado = df.copy()
    for coluna, (inferior, superior) in limites.items():
        resultado[coluna] = resultado[coluna].clip(inferior, superior)
    return resultado


def preparar_dados(df_treino, df_teste, colunas_numericas, colunas_categoricas):
    """Preenche nulos, cria a nova coluna e transforma textos em números."""
    # Usamos a mediana porque ela é menos afetada por valores muito altos.
    imputador_numerico = SimpleImputer(strategy="median")
    imputador_categorico = SimpleImputer(strategy="most_frequent")

    treino = df_treino.copy()
    teste = df_teste.copy()
    treino[colunas_numericas] = imputador_numerico.fit_transform(treino[colunas_numericas])
    teste[colunas_numericas] = imputador_numerico.transform(teste[colunas_numericas])
    treino[colunas_categoricas] = imputador_categorico.fit_transform(treino[colunas_categoricas])
    teste[colunas_categoricas] = imputador_categorico.transform(teste[colunas_categoricas])

    # A nova coluna é criada depois de preencher os valores nulos.
    for base in (treino, teste):
        base["comprometimento_renda"] = (base["loan_amnt"] / base["person_income"]) * 100
        base["comprometimento_renda"] = base["comprometimento_renda"].replace([np.inf, -np.inf], np.nan)
    # Se houver renda igual a zero, usamos a mediana para evitar infinito.
    mediana_comprometimento = treino["comprometimento_renda"].median()
    treino["comprometimento_renda"] = treino["comprometimento_renda"].fillna(mediana_comprometimento)
    teste["comprometimento_renda"] = teste["comprometimento_renda"].fillna(mediana_comprometimento)

    numericas_finais = colunas_numericas + ["comprometimento_renda"]
    limites = limites_iqr(treino, numericas_finais)
    treino = aplicar_clipping(treino, limites)
    teste = aplicar_clipping(teste, limites)

    pre_processador = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numericas_finais),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), colunas_categoricas),
        ],
        verbose_feature_names_out=False,
    )
    x_treino = pd.DataFrame(pre_processador.fit_transform(treino), index=treino.index,
                             columns=pre_processador.get_feature_names_out())
    x_teste = pd.DataFrame(pre_processador.transform(teste), index=teste.index,
                            columns=pre_processador.get_feature_names_out())
    return x_treino, x_teste, numericas_finais, limites


def balancear_somente_treino(x_treino, y_treino):
    """Cria exemplos da classe menor somente no treino."""
    smote = SMOTE(random_state=RANDOM_STATE)
    x_balanceado, y_balanceado = smote.fit_resample(x_treino, y_treino)
    return pd.DataFrame(x_balanceado, columns=x_treino.columns), pd.Series(y_balanceado, name=y_treino.name)


def escalar_apenas_numericas(x_treino, x_teste, colunas_numericas):
    """Deixa os números em uma escala parecida para o KNN."""
    scaler = StandardScaler()
    treino_escalado = x_treino.copy()
    teste_escalado = x_teste.copy()
    treino_escalado[colunas_numericas] = scaler.fit_transform(x_treino[colunas_numericas])
    teste_escalado[colunas_numericas] = scaler.transform(x_teste[colunas_numericas])
    return treino_escalado, teste_escalado


def testar_modelos(modelos, x_treino, y_treino, x_teste, y_teste, nome_modelo):
    """Testa as opções de cada modelo no treino e no teste."""
    resultados = []
    treinados = {}
    for parametro, modelo in modelos.items():
        modelo.fit(x_treino, y_treino)
        pred_treino = modelo.predict(x_treino)
        pred_teste = modelo.predict(x_teste)
        resultados.append({
            "modelo": nome_modelo,
            "hiperparametro": parametro,
            "acuracia_treino": accuracy_score(y_treino, pred_treino),
            "acuracia_teste": accuracy_score(y_teste, pred_teste),
            "f1_treino_inadimplente": f1_score(y_treino, pred_treino),
            "f1_teste_inadimplente": f1_score(y_teste, pred_teste),
        })
        treinados[parametro] = modelo
    return pd.DataFrame(resultados), treinados


def avaliar_modelo(nome, modelo, x_teste, y_teste, pasta_saida):
    """Mostra as métricas e a matriz de confusão do modelo escolhido."""
    previsoes = modelo.predict(x_teste)
    print(f"\n{'=' * 70}\nAVALIAÇÃO FINAL - {nome}\n{'=' * 70}")
    print(classification_report(y_teste, previsoes, target_names=["Em dia (0)", "Inadimplente (1)"]))
    matriz = pd.crosstab(pd.Series(y_teste, name="Real"), pd.Series(previsoes, name="Previsto"))
    print("Matriz de confusão:\n", matriz)
    display = ConfusionMatrixDisplay.from_predictions(
        y_teste, previsoes, display_labels=["Em dia (0)", "Inadimplente (1)"], cmap="Blues"
    )
    display.ax_.set_title(f"Matriz de confusão - {nome}")
    salvar_figura(f"matriz_confusao_{nome.lower().replace(' ', '_')}.png", pasta_saida)
    return previsoes