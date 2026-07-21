"""Projeto: previsão de inadimplência bancária."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from funcoes import (
    RANDOM_STATE, avaliar_modelo, balancear_somente_treino, escalar_apenas_numericas,
    executar_eda, plotar_boxplots, preparar_dados, testar_modelos,
)


BASE_DIR = Path(__file__).resolve().parent
CAMINHO_DADOS = BASE_DIR / "credit_risk_dataset.csv"
PASTA_GRAFICOS = BASE_DIR / "graficos"
COLUNA_ALVO = "loan_status"


def main():
    # ================================================================
    # FASE 1 - ANÁLISE EXPLORATÓRIA DE DADOS (EDA)
    # ================================================================
    df = pd.read_csv(CAMINHO_DADOS)
    executar_eda(df, COLUNA_ALVO, PASTA_GRAFICOS)

    # A variável alvo é desbalanceada, portanto acurácia isolada é insuficiente.
    # O heatmap e os histogramas mostram escalas e distribuições distintas,
    # justificando imputação robusta, clipping e escalonamento para o KNN.
    # Existem mais clientes que pagam em dia do que inadimplentes.
    # Por isso, não basta olhar apenas a acurácia do modelo.
    # Os gráficos mostram valores em escalas diferentes e alguns valores extremos.
    # Então, usamos mediana para nulos, clipping para extremos e escala no KNN.

    # ================================================================
    # FASE 2 - TRATAMENTO E LIMPEZA (DATA PREP)
    # ================================================================
    duplicadas = df.duplicated().sum()
    df = df.drop_duplicates().copy()
    print(f"\nFASE 2: {duplicadas} linhas duplicadas removidas.")
    print("Nulos antes da imputação (será ajustada APENAS no treino):")
    print(df.isna().sum()[df.isna().sum() > 0])

    colunas_numericas = df.drop(columns=COLUNA_ALVO).select_dtypes(include="number").columns.tolist()
    colunas_categoricas = df.drop(columns=COLUNA_ALVO).select_dtypes(exclude="number").columns.tolist()
    plotar_boxplots(df, colunas_numericas, PASTA_GRAFICOS)

    # Decisão: será feito um recorte pelo IQR, calculado somente no treino, para reduzir o efeito de extremos no KNN sem eliminar clientes da amostra, mantendo uma comparação mais justa.
    # Foi usado o clipping, reduzindo os valores extremos, mas não foram deletados os clientes, pois o KNN é mais sensível a números muito altos ou baixos.

    # ================================================================
    # FASE 3 - FEATURE ENGINEERING
    # ================================================================
    # comprometimento_renda será criada dentro de preparar_dados APÓS a imputação: (loan_amnt / person_income) * 100.
    # A nova coluna é criada depois de preencher os nulos:
    # (valor do empréstimo / renda) * 100.

    # ================================================================
    # FASE 4 - SPLIT, ENCODING, BALANCEAMENTO E ESCALONAMENTO
    # ================================================================
    x = df.drop(columns=COLUNA_ALVO)
    y = df[COLUNA_ALVO]
    x_treino_bruto, x_teste_bruto, y_treino, y_teste = train_test_split(
        x, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    print("\nProporção de inadimplência:")
    print(pd.DataFrame({"treino": y_treino.value_counts(normalize=True),
                        "teste": y_teste.value_counts(normalize=True)}))

    x_treino, x_teste, numericas_finais, limites = preparar_dados(
        x_treino_bruto, x_teste_bruto, colunas_numericas, colunas_categoricas
    )
    print("\nNova coluna criada: comprometimento_renda.")
    print("Limites de clipping IQR aprendidos no treino:", limites)

    # SMOTE é aplicado somente em X/y de treino, nunca no teste.

    x_treino_bal, y_treino_bal = balancear_somente_treino(x_treino, y_treino)
    print("\nClasses após SMOTE (somente treino):")
    print(y_treino_bal.value_counts())

    # KNN exige distância comparável: escalar só contínuas, não as dummies.
    # O KNN compara distâncias. Por isso, os números precisam de escala.
    x_treino_knn, x_teste_knn = escalar_apenas_numericas(
        x_treino_bal, x_teste, numericas_finais
    )
    # A árvore usa x_treino_bal/x_teste SEM StandardScaler: seus cortes são monotônicos e independentes de escala (ex.: renda <= 50.000).
    # A árvore não precisa de escala, pois ela separa os dados por regras de corte.

    # ================================================================
    # FASE 5 - MODELAGEM E DIAGNÓSTICO DE OVERFITTING
    # ================================================================
    modelos_knn = {
        f"K={k}": KNeighborsClassifier(n_neighbors=k) for k in [3, 5, 7, 9]
    }
    resultados_knn, knn_treinados = testar_modelos(
        modelos_knn, x_treino_knn, y_treino_bal, x_teste_knn, y_teste, "KNN"
    )

    modelos_arvore = {
        f"max_depth={profundidade}": DecisionTreeClassifier(
            max_depth=profundidade, random_state=RANDOM_STATE, class_weight="balanced"
        )
        for profundidade in [3, 5, 7, None]
    }
    resultados_arvore, arvores_treinadas = testar_modelos(
        modelos_arvore, x_treino_bal, y_treino_bal, x_teste, y_teste, "Árvore"
    )
    resultados = pd.concat([resultados_knn, resultados_arvore], ignore_index=True)
    print("\nTabela de validação (comparar treino x teste para detectar overfitting):")
    print(resultados.sort_values("f1_teste_inadimplente", ascending=False).round(4).to_string(index=False))
    resultados.to_csv(BASE_DIR / "resultados_validacao.csv", index=False)

    # Seleção objetiva: maior F1 de inadimplência no TESTE, pois essa classe é
    # minoritária e é a de maior risco financeiro. Uma diferença treino-teste
    # muito grande indica overfitting; avalie-a junto com a tabela impressa.
    # Foi escolhido o maior F1 no teste para a classe dos inadimplentes.
    # Também foi observado se treino e teste ficaram muito diferentes (overfitting).
    melhor_knn_param = resultados_knn.loc[resultados_knn["f1_teste_inadimplente"].idxmax(), "hiperparametro"]
    melhor_arvore_param = resultados_arvore.loc[resultados_arvore["f1_teste_inadimplente"].idxmax(), "hiperparametro"]
    melhor_knn = knn_treinados[melhor_knn_param]
    melhor_arvore = arvores_treinadas[melhor_arvore_param]
    print(f"\nMelhor KNN: {melhor_knn_param}; melhor Árvore: {melhor_arvore_param}.")

    # ================================================================
    # FASE 6 - AVALIAÇÃO E VEREDITO DE NEGÓCIO
    # ================================================================
    avaliar_modelo(f"KNN ({melhor_knn_param})", melhor_knn, x_teste_knn, y_teste, PASTA_GRAFICOS)
    avaliar_modelo(f"Arvore ({melhor_arvore_param})", melhor_arvore, x_teste, y_teste, PASTA_GRAFICOS)

    # Comentário de negócio para o relatório:
    # Falso Positivo: bom pagador marcado como risco. O banco pode recusar ou
    # encarecer crédito rentável, perdendo receita e piorando a experiência.
    # Falso Negativo: inadimplente marcado como seguro. O banco concede crédito
    # com risco subestimado e pode perder principal, juros e custos de cobrança.
    # Em geral, o Falso Negativo é o erro mais oneroso; por isso, além de F1,
    # priorize recall da classe 1 e compare as matrizes antes de decidir produção.
    # Falso Positivo: o banco considera um bom cliente como risco e pode perder vendas.
    # Falso Negativo: o banco libera crédito para quem pode não pagar.
    # Normalmente, o Falso Negativo custa mais para o banco.


if __name__ == "__main__":
    main()