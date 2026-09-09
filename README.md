# Previsão de Bigramas e Etiquetagem Morfossintática

## Visão Geral do Projeto

Este repositório contém a implementação completa, os conjuntos de dados e a avaliação quantitativa do **Exercício Prático 1 (EP1)**.

O projeto aborda dois problemas centrais em Processamento de Linguagem Natural (PLN) utilizando o corpus *Porttinari UD*:

1. **Parte A — Modelo de Linguagem de Bigramas**: Construção e avaliação de um modelo de previsão de palavras baseado na probabilidade condicional de ocorrência da próxima palavra dada a palavra anterior.


2. **Parte B — Etiquetagem Morfossintática (POS Tagging)**: Implementação de um Modelo Oculto de Markov (HMM) de 1ª ordem integrado ao Algoritmo de Viterbi para inferência da sequência ótima de classes gramaticais.

## Estrutura do Repositório

O projeto foi estruturado para ser executado de forma unificada. Os principais arquivos e suas funções no pipeline são:

* **`ep1.py` / `script.py**`: Script principal que integra o pré-processamento do corpus, treinamento das matrizes de contagem, execução do gerador de bigramas, rotina de POS tagging via Viterbi e cálculo das métricas de desempenho.


* **`HMM.py`**: Módulo contendo a estrutura base para a modelagem do Hidden Markov Model e execução do algoritmo de Viterbi.


* **`pt_porttinari-ud-train.conllu`**: Base de dados de treinamento anotada no formato Universal Dependencies.


* **`pt_porttinari-ud-dev.conllu`**: Base de dados de desenvolvimento/validação.


* **`pt_porttinari-ud-test.conllu`**: Base de dados de teste (padrão-ouro) para avaliação final dos modelos.


* **`predictions.txt`**: Arquivo gerado contendo as sequências de palavras e de etiquetas morfossintáticas previstas pelo sistema.


* **`results.txt`**: Arquivo de saída detalhado com todas as tabelas de acurácia, precisão, cobertura, medida-F e análise de erros.


* **`Report.pdf`**: Relatório em formato PDF com a fundamentação teórica, análises qualitativas e conclusões do projeto.



---

## Instruções de Execução

Ambas as etapas (Parte A e Parte B) foram consolidadas no arquivo principal. Para processar os dados, treinar os modelos e gerar os relatórios de resultados, execute:

```bash
python ep1.py

```

A execução criará automaticamente na raiz do projeto os arquivos de saída `predictions.txt` e `results.txt`.

---

## Detalhamento Técnico e Resultados

### Parte A: Modelo de Previsão por Bi-gramas

#### Metodologia e Implementação

* **Estrutura de Dados**: As frequências de transição de palavras foram armazenadas em um dicionário de dicionários aninhados `count[w1][w2]`, onde `w1` é o token antecedente e `w2` o token consequente.


* **Pré-processamento**: O corpus foi lido sentença por sentença utilizando a função `conllu.parse_incr`. Foram descartados os *multi-word tokens* (mantendo apenas tokens onde `isinstance(token["id"], int)`), todas as palavras foram convertidas para minúsculas e foram inseridos os delimitadores especiais de início de sentença (`<s>`) e fim de sentença (`<e>`).


* **Tratamento de Suavização**: Embora a suavização de Laplace tenha sido implementada inicialmente, optou-se por **não aplicá-la** às contagens finais. O motivo foi a restrição de memória: incluir explicitamente todas as combinações do produto cartesiano do vocabulário causaria estouro de memória e inviabilizaria o processamento. Dessa forma, o modelo trabalhou com probabilidades condicionais $P(w_i \mid w_{i-1})$ calculadas estritamente sobre os bigramas observados no conjunto de treino.



#### Exemplos Qualitativos (Padrão-Ouro vs. Previsão por Bigramas)

1. **Exemplo 1**:
* *Padrão-Ouro*: o capitão américa também bajulou o tucano .


* *Previsto*: a que de latina a , que se `<e>`



2. **Exemplo 2**:
* *Padrão-Ouro*: a odebrecht pagou 300 % a mais por o direito de explorar o aeroporto de o galeão .


* *Previsto*: a o , r$ km de o de a que a o seus que . o que . `<e>`



3. **Exemplo 3**:
* *Padrão-Ouro*: em o começo de o século , a jbs/friboi chegava a o grupo de as 400 maiores .


* *Previsto*: a o que de o que 20 o o , a o que de o pessoas homens de `<e>`




#### Desempenho Quantitativo

| Métrica | Valor Obtido |
| --- | --- |
| **Acurácia Global** | **18,7023%**<br> |
| **Precisão Média** | **0,0119**<br> |
| **Cobertura (Recall) Média** | **0,0117**<br> |
| **Medida-F Média** | **0,0104**<br> |

#### Análise do Modelo de Bigramas

* **Limitação Contextual**: A baixa acurácia global (18,70%) e a Medida-F média de ~0,01 decorrem do fato de modelos de bigramas considerarem apenas o token imediatamente anterior, sendo incapazes de capturar dependências sintáticas e semânticas de médio e longo alcance.


* **Incoerência Gramatical**: As sequências preditas exibem forte presença de determinantes e preposições de alta frequência ("a", "de", "que", "o"), gerando padrões repetitivos sem coerência sintática.


* **Casos com Medida-F = 1,0**: Tokens como *ronaldo*, *wars*, *schulzinger*, *maduro*, *gaga*, *vettel* e *jato* obtiveram medida-F máxima por aparecerem em contextos altamente específicos e não ambíguos no corpus. O token especial de fim de sentença `<e>` obteve Medida-F de **0,997**, indicando eficácia no aprendizado do encerramento das frases.



---

### Parte B: Etiquetagem Morfossintática (POS Tagging)

#### Metodologia e Implementação

* **Estruturação do HMM**: As tabelas de probabilidade de transição $A[\text{tag}_1][\text{tag}_2]$ e de emissão $B[\text{tag}][\text{word}]$ foram implementadas como dicionários aninhados, otimizando o consumo de memória ao armazenar apenas pares efetivamente observados no treino.


* **Ordem da Cadeia de Markov**: Embora o enunciado sugerisse uma cadeia de 2ª ordem, optou-se por implementar uma **cadeia de Markov de 1ª ordem** devido à elevada complexidade no tratamento e representação de dependências entre pares de estados consecutivos.


* **Algoritmo de Decodificação**: Utilizou-se uma versão adaptada do algoritmo de Viterbi contida em `HMM.py`. Como o algoritmo de Baum-Welch implementado não apresentou convergência correta, alimentou-se o algoritmo de Viterbi com a distribuição inicial de probabilidades $\mu_0$ obtida diretamente do treinamento supervisionado.



#### Exemplos Qualitativos (Padrão-Ouro vs. Etiquetas Preditas)

1. **Exemplo 1**:
* *Padrão-Ouro*: DET PROPN PROPN ADV VERB DET NOUN PUNCT


* *Previsto*: DET PROPN PROPN ADV VERB DET NOUN PUNCT




2. **Exemplo 2**:
* *Padrão-Ouro*: DET PROPN VERB NUM SYM ADP ADV ADP DET NOUN ADP VERB DET NOUN ADP DET PROPN PUNCT


* *Previsto*: DET PROPN VERB NUM SYM ADP ADV ADP DET NOUN ADP VERB DET NOUN ADP DET PROPN PUNCT




3. **Exemplo 3**:
* *Padrão-Ouro*: ADP DET NOUN ADP DET NOUN PUNCT DET PROPN VERB ADP DET NOUN ADP DET NUM ADJ PUNCT


* *Previsto*: ADP DET NOUN ADP DET NOUN PUNCT DET NOUN VERB ADP DET NOUN ADP DET NUM ADJ PUNCT




4. **Exemplo 4**:
* *Padrão-Ouro*: DET NOUN ADJ VERB ADP DET NOUN PUNCT ADP NOUN PUNCT AUX VERB ADP SYM NUM PUNCT


* *Previsto*: DET PROPN PROPN VERB ADP DET NOUN PUNCT ADP NOUN PUNCT AUX VERB ADP SYM NUM PUNCT




5. **Exemplo 5**:
* *Padrão-Ouro*: PRON AUX NOUN ADP DET PROPN PUNCT PRON PRON VERB DET NOUN PUNCT VERB PROPN PUNCT


* *Previsto*: PRON AUX NOUN ADP DET PROPN PUNCT PRON PRON VERB DET NOUN PUNCT VERB PROPN PUNCT





#### Desempenho Quantitativo Geral

| Métrica | Valor Obtido |
| --- | --- |
| **Acurácia Global** | **89,1416%**<br> |
| **Precisão Média** | **0,8422**<br> |
| **Cobertura (Recall) Média** | **0,8048**<br> |
| **Medida-F Média** | **0,8197**<br> |

#### Ranking de Desempenho por Categoria Morfossintática (POS Tag)

| Tag | Precisão | Cobertura (Recall) | Medida-F (F1) |
| --- | --- | --- | --- |
| **PUNCT** | 1,000 | 1,000 | **1,000**<br> |
| **SYM** | 1,000 | 0,992 | **0,996**<br> |
| **ADP** | 0,986 | 0,984 | **0,985**<br> |
| **CCONJ** | 0,990 | 0,973 | **0,982**<br> |
| **DET** | 0,964 | 0,981 | **0,972**<br> |
| **AUX** | 0,947 | 0,977 | **0,962**<br> |
| **ADV** | 0,942 | 0,927 | **0,934**<br> |
| **NOUN** | 0,915 | 0,952 | **0,933**<br> |
| **NUM** | 0,947 | 0,905 | **0,926**<br> |
| **VERB** | 0,929 | 0,914 | **0,921**<br> |
| **PRON** | 0,878 | 0,864 | **0,871**<br> |
| **ADJ** | 0,787 | 0,847 | **0,816**<br> |
| **PROPN** | 0,857 | 0,738 | **0,793**<br> |
| **SCONJ** | 0,777 | 0,732 | **0,754**<br> |
| **INTJ** | 1,000 | 0,600 | **0,750**<br> |
| **X** | 0,400 | 0,295 | **0,340**<br> |
| **PART** | 0,000 | 0,000 | **0,000**<br> |

---

## Análise Detalhada de Erros de Etiquetagem

### Tokens com Maior Número Absoluto de Erros

A tabela a seguir apresenta os tokens do conjunto de teste que registraram a maior frequência de erros absolutos de etiquetagem:

| Token | Ocorrências Corretas (Acertos) | Ocorrências Incorretas (Erros) | Taxa de Erro Relativa (%) |
| --- | --- | --- | --- |
| **que** | 572 | 125 | 17,93%

 |
| **0** | 1623 | 90 | 5,25%

 |
| **a** | 1842 | 80 | 4,16%

 |
| **como** | 76 | 51 | 40,16%

 |
| **se** | 166 | 48 | 22,43%

 |
| **até** | 36 | 32 | 47,06%

 |
| **um** | 272 | 27 | 9,03%

 |
| **uma** | 239 | 17 | 6,64%

 |
| **as** | 313 | 14 | 4,28%

 |
| **tem** | 52 | 13 | 20,00%

 |
| **já** | 54 | 11 | 16,92%

 |
| **quando** | 29 | 10 | 25,64%

 |
| **havia** | 8 | 9 | 52,94%

 |
| **quanto** | 1 | 8 | 88,89%

 |
| **mais** | 159 | 7 | 4,22%

 |
| **OS** | 407 | 7 | 1,69%

 |
| **todos** | 11 | 7 | 38,89%

 |
| **nem** | 12 | 7 | 36,84%

 |
| **foi** | 118 | 6 | 4,84%

 |
| **banco** | 6 | 6 | 50,00%

 |
| **polícia** | 16 | 6 | 27,27%

 |
| **civil** | 3 | 6 | 66,67%

 |
| **poder** | 7 | 6 | 46,15%

 |
| **central** | 1 | 6 | 85,71%

 |
| **rei** | 1 | 6 | 85,71%

 |

### Diagnóstico Sintático dos Erros

1. **Ambiguidade Gramatical de Tokens Funcionais**: Tokens como `"que"`, `"como"`, `"se"`, `"até"` e `"quando"` possuem altíssima flexibilidade funcional em português (podendo atuar como pronome relativo, conjunção subordinativa, conjunção coordenativa, advérbio ou preposição).


2. **Limitação da Ordem 1 no HMM**: Por considerar apenas a transição da etiqueta imediatamente anterior ($t_{i-1} \rightarrow t_i$), o modelo não possui contexto sintático suficiente para desambiguar orações subordinadas introduzidas por `"que"` ou construções condicionais/pronominais com `"se"`.


3. **Classes Abertas e Nomes Próprios**: Palavras polissêmicas comuns como `"banco"`, `"poder"`, `"civil"` e `"central"` sofrem ambiguidades entre substantivos, verbos e adjetivos, levando a erros quando ocorrem em posições atípicas na frase.


