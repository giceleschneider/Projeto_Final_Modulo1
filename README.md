# Previsão de inadimplência bancária

## Descrição do problema de negócio

Um banco quer prever se um cliente vai pagar o empréstimo em dia ou se pode ficar inadimplente.

- `loan_status = 0`: cliente que paga em dia.
- `loan_status = 1`: cliente inadimplente.

Essa previsão ajuda o banco a tomar decisões de crédito mais seguras. Aprovar crédito para quem não vai pagar pode gerar prejuízo. Negar crédito para um bom cliente pode fazer o banco perder uma venda e lucro.

## Resumo executivo

A base original tem **32.581 linhas** e **12 colunas**. Foram encontradas e removidas **165 linhas duplicadas**, ficando **32.416 clientes** para a análise.

O principal resultado da EDA foi o desbalanceamento da variável alvo: **78,13%** dos clientes pagam em dia e **21,87%** são inadimplentes. Por isso, não é correto olhar apenas a acurácia. Também foram encontrados valores nulos em `person_emp_length` (895) e `loan_int_rate` (3.116). Esses dados foram preenchidos pela mediana, pois a base possui valores extremos.

Os gráficos também mostraram valores muito altos em algumas colunas, como renda e idade. Foi usado clipping para diminuir esses extremos sem excluir clientes. A coluna `comprometimento_renda` foi criada para mostrar a porcentagem da renda comprometida pelo empréstimo.

Nos testes, a **Árvore de Decisão com `max_depth=7`** teve o melhor resultado geral: **92,61% de acurácia** e **F1 de 80,15%** para inadimplentes. O melhor KNN foi o `K=9`, com **84,15% de acurácia** e **F1 de 67,53%**.

Por desempenho geral, a Árvore de Decisão foi o melhor modelo. Porém, o KNN deixou de identificar 349 inadimplentes, enquanto a árvore de profundidade 7 deixou 451. Como o falso negativo é o erro mais caro para o banco, a decisão final depende do custo definido pelo banco: para evitar mais calotes, o KNN pode ser preferido; para um resultado geral mais equilibrado, a Árvore de Decisão é a recomendação.

## Arquivos

- `main.py`: execução das seis fases do trabalho.
- `funcoes.py`: funções de EDA, preparação, modelagem e avaliação.
- `loan_data.csv`: base de dados 

## Como executar

Instale as bibliotecas necessárias:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
```

Depois, execute:

```bash
python main.py
```

O programa mostra no terminal a análise, a comparação dos modelos e os relatórios. Os gráficos ficam na pasta `graficos/` e a tabela de comparação fica em `resultados_validacao.csv`.

## Justificativas técnicas para apresentar

**Nulos:** usamos a **mediana** nos números, porque ela não muda muito quando existem valores extremos. Nas colunas de texto, usamos o valor que mais aparece. Isso é calculado no treino e depois usado no teste.

**Outliers:** os boxplots mostram valores muito altos ou baixos. Escolhemos o **clipping pelo IQR**: os valores são reduzidos até um limite, mas nenhum cliente é excluído. Isso ajuda o KNN. A árvore não precisa de escala porque trabalha com regras de corte.

**Balanceamento:** há menos inadimplentes na base. O SMOTE é usado somente no treino. Assim, o teste continua parecido com uma situação real.

**Overfitting:** a tabela `resultados_validacao.csv` compara treino e teste. Se o resultado no treino for muito melhor, o modelo pode estar decorando os dados. O programa escolhe o maior F1 para os inadimplentes no teste.

## Veredito de negócio

- **Falso Positivo:** um bom pagador é classificado como risco. Isso pode gerar recusa indevida, perda de juros/receita e pior experiência do cliente.
- **Falso Negativo:** um mau pagador é classificado como seguro. O banco libera crédito com risco subestimado e pode perder principal, juros e gastar com cobrança.

Em geral, o falso negativo é o mais grave. Portanto, escolha o modelo que identifica melhor os inadimplentes no teste, sem ter um resultado muito diferente entre treino e teste.
