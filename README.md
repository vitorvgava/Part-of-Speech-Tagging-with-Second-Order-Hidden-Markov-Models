# MAC0508 — EP1: Previsão de Bigramas e Etiquetagem Morfossintática

Este repositório contém a implementação e a avaliação do **Exercício Prático 1 (EP1)** da disciplina **MAC0508 — Introdução ao Processamento de Língua Natural** (IME-USP)[cite: 2]. 

O trabalho abrange a aplicação de métodos estatísticos sobre o corpus *Porttinari UD*, dividindo-se em duas tarefas principais: a **geração e previsão de sequências por modelo de linguagem de bigramas** e a **etiquetagem morfossintática (POS Tagging) via Modelo Oculto de Markov (HMM) e Algoritmo de Viterbi**[cite: 2].

---

## Estrutura do Repositório

De acordo com os arquivos do projeto e a execução dos experimentos[cite: 2]:

* **`script.py` / `ep1.py`**: Código principal responsável pelo carregamento dos dados, pré-processamento, treinamento dos modelos, decodificação e cálculo das métricas de avaliação[cite: 2].
* **`HMM.py`**: Módulo contendo a implementação do Modelo Oculto de Markov e a rotina do algoritmo de Viterbi para decodificação de etiquetas[cite: 2].
* **`pt_porttinari-ud-train.conllu`**: Conjunto de dados de treino no formato CoNLL-U[cite: 2].
* **`pt_porttinari-ud-dev.conllu`**: Conjunto de dados para ajuste/validação[cite: 2].
* **`pt_porttinari-ud-test.conllu`**: Conjunto de dados de teste (padrão-ouro) para avaliação das predições[cite: 2].
* **`predictions.txt`**: Saída contendo as sequências de palavras e etiquetas geradas pelo modelo[cite: 2].
* **`results.txt`**: Arquivo com os relatórios detalhados das métricas e rankings de desempenho[cite: 2].
* **`Report.pdf`**: Relatório técnico com a fundamentação teórica e discussão dos resultados obtidos[cite: 2].

---

## Como Executar

Para rodar o pipeline completo de treinamento e avaliação, gerando os arquivos `predictions.txt` e `results.txt`[cite: 2], execute o seguinte comando no terminal:

```bash
python script.py
