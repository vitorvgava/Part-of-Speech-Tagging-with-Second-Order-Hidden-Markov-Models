# EP1 - Etiquetagem Morfossintática
# Vitor Voigt Gava - 14611842

from conllu import parse_incr
import numpy as np
from HMM import HMM

# Retorna argmax_w count[token][w]
def next_token(token, count):
    # token pode ser desconhecido
    options = count[token] if token in count else count["<desc>"]
    return max(options, key=options.get) 

# Distância (soma de quadrados) entre dois modelos (A,B,pi)
def dist(A1, B1, pi1, A2, B2, pi2):
    sum = 0.0
    for key in A1:
        for t in A1[key]:
            sum += (A1[key][t] - A2[key][t]) ** 2
    for key in B1:
        for w in B1[key]:
            sum += (B1[key][w] - B2[key][w]) ** 2

    sum += ((pi1 - pi2) ** 2).sum()
    return sum

# Retorna contagens de bigramas (count), matrizes A, B e vetor pi estimado por contagem
# A: dicionário de transições t1 -> {t2: contagem}
# B: dicionário de emissões tag -> {palavra: contagem}
# pi: vetor de contagens iniciais (normalizado no final)
def train(filename):
    count = {}
    A = {}                    #{ t1: { t2: # ,...}, ...}
    B = {}                    #{ t: {w: $, ...}, ...}
    pi = 17 * [0]
    for tag in etq:
        B[tag] = {}
    observations = []

    # lê o corpus em formato CoNLL-U, sentença por sentença
    with open(filename, "r", encoding="utf-8") as corpus:
        for sentence in parse_incr(corpus):

            # extrai tags e tokens (filtrando linhas com ids inteiros)
            tags = [token["upostag"] for token in sentence if isinstance(token["id"], int)]
            filter = [token["form"].lower() for token in sentence if isinstance(token["id"], int)]
            sentence = ["<s>"] + filter + ["<e>"]
            observations += filter  # acumula todas as observações para usar em Baum-Welch

            # atualiza contagens de emissões e contagem inicial pi
            for t, w in zip(tags, filter):
                pi[etq[t]] += 1
                if w in B[t]:
                    B[t][w] += 1
                else:
                    B[t][w] = 1

            # contagem de transições entre tags (bigramas de tags)
            for t1, t2 in zip(tags, tags[1:]):
                if t1 not in A:
                    A[t1] = {}
                if t2 not in A[t1]:
                    A[t1][t2] = 1
                else:
                    A[t1][t2] += 1

            # contagem de bigramas de palavras
            for w1, w2 in zip(sentence, sentence[1:]):
                if w1 in count:
                    if w2 in count[w1]:
                        count[w1][w2] += 1
                    else:
                        count[w1][w2] = 1
                else:
                    count[w1] = {w2: 1}
    # normaliza vetor inicial
    pi = np.array(pi)
    pi = pi / pi.sum()

    return count, A, B, pi, observations

# Recebe μ^s e retorna μ^{s+1}
# Hipótese: cadeia de ordem 1
# Não está funcionado =(
# Implementação de Baum-Welch usando dicionários
def baum_welch(obs, A, B, pi):
    N = 17
    T = 117972        # número de palavras no corpus 
    alpha = np.zeros((N, T + 1), dtype=float)
    beta  = np.zeros((N, T + 1), dtype=float)
    alpha[:, 0] = pi
    beta[:, T] = np.ones(N)  

    # forward (alpha)
    # alpha_i(t) = sum_j alpha_j(t-1) * a_{j,i} * b_i(o_t)
    for t in range(1, T + 1):
        ot = obs[t - 1]             
        for i in range(N):        
            bi = B.get(etq_inv[i], {}).get(ot, 0)  # prob. emissão (ou 0 se desconhecida)
            s = 0.0
            for j in range(N):     
                aji = A.get(etq_inv[j], {}).get(etq_inv[i], 0)  # prob. transição (ou 0)
                s += alpha[j, t - 1] * aji
            alpha[i, t] = s * bi

    # backward (beta)
    # beta_i(t) = sum_j a_{i,j} * b_j(o_{t+1}) * beta_j(t+1)
    for t in range(T - 1, -1, -1):  
        ot1 = obs[t]             
        for i in range(N):
            s = 0.0
            for j in range(N):
                aij = A.get(etq_inv[i], {}).get(etq_inv[j], 0)  
                bj = B.get(etq_inv[j], {}).get(ot1, 0)       
                s += aij * bj * beta[j, t + 1]
            beta[i, t] = s

    # calcula chi_t(i,j) = alpha_i(t) * a_{i,j} * b_j(o_{t+1}) * beta_j(t+1)
    chi = np.zeros((17, 17, T), dtype=float) 
    for t in range(T):                      
        ot1 = obs[t]                   
        for i in range(17):
            ai_t = alpha[i, t]            
            for j in range(17):
                aij = A.get(etq_inv[i], {}).get(etq_inv[j], 0)  
                bj = B.get(etq_inv[j], {}).get(ot1, 0)       
                chi[i, j, t] = ai_t * aij * bj * beta[j, t + 1]

    # soma sobre todos os estados i,j para cada t
    den = np.array(chi.sum(axis=(0,1)), dtype=float)  

    # normaliza de forma segura: evita divisão por zero e NaNs
    p = np.zeros_like(chi, dtype=float)            
    eps = 1e-12
    nonzero = den > eps

    if nonzero.any():
        p[:, :, nonzero] = chi[:, :, nonzero] / den[None, None, nonzero]

    p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)

    # gamma[i,t] = sum_j p[i,j,t]
    gamma = p.sum(axis=1)      

    # atualização de pi (prob. inicial a partir de gamma)
    pi_new = gamma[:, 0]

    # atualização de A (transições)
    A_new = {i: {} for i in A}
    for i in range(N):
        for j in range(N):
            denom = gamma[i, :-1].sum()
            if denom > 0:
                A_new.setdefault(etq_inv[i], {})[etq_inv[j]] = p[i, j, :].sum() / denom
            else:
                A_new.setdefault(etq_inv[i], {})[etq_inv[j]] = 0.0

    # atualização de B (emissões)
    B_new = {j: {} for j in B}
    for j in range(N):
        total_gamma = gamma[j, :].sum()
        for k in range(len(obs) + 1):
            mask = (obs == k)
            numer = gamma[j, mask].sum()
            if total_gamma > 0:
                B_new.setdefault(etq_inv[j], {})[k] = numer / total_gamma
            else:
                B_new.setdefault(etq_inv[j], {})[k] = 0.0

    return A_new, B_new, pi_new

# Suavização de Laplace 
# Não utilizado - Gera OVERFLOW
def laplace_smoothing(count, A, B):

    V = len(vocab)
    for w1 in count:
        total_count = sum(count[w1].values())
        for w2 in vocab:
            c = count[w1].get(w2, 0)
            count[w1][w2] = (c + 1) / (total_count + V)
    
    for t1 in A:
        total_count = sum(A[t1].values())
        for t2 in A:
            c = A[t1].get(t2, 0)
            A[t1][t2] = (c + 1) / (total_count + 17)
         
    for t in B:
        total_count = sum(B[t].values())
        for w in vocab:
            c = B[t].get(w, 0)
            B[t][w] = (c + 1) / (total_count + V)

# Utilizado no lugar da suavização
def normalize(count, A, B):
    # Normaliza count (bigrams)
    for w1 in count:
        total_count = sum(count[w1].values())
        if total_count > 0:
            for w2 in count[w1]:
                count[w1][w2] /= total_count

    # Normaliza A (transições entre tags)
    for t1 in A:
        total_count = sum(A[t1].values())
        if total_count > 0:
            for t2 in A[t1]:
                A[t1][t2] /= total_count

    # Normaliza B (emissões)
    for t in B:
        total_count = sum(B[t].values())
        if total_count > 0:
            for w in B[t]:
                B[t][w] /= total_count

# Etapa de validação
def validation(filename, count, B):
    with open(filename, "r", encoding="utf-8") as corpus:
        
        count["<desc>"] = {}
        for tag in B:
            B[tag]["<desc>"] = 0

        for sentence in parse_incr(corpus):

            tags = [token["upostag"] for token in sentence if isinstance(token["id"], int)]
            filter = [token["form"].lower() for token in sentence if isinstance(token["id"], int)]
            sentence = filter + ["<e>"]

            for t, w in zip(tags, filter):
                if w not in count:
                    B[t]["<desc>"] += 1

            for w1, w2 in zip(sentence, sentence[1:]):
                if w1 not in count:
                    if w2 in count["<desc>"]:
                        count["<desc>"][w2] += 1
                    else:
                        count["<desc>"][w2] = 1

# Etapa de avaliação no corus teste
def evaluation(filename, count, A, B, pi):
    hmm = HMM(A, B, list(etq.keys()), vocab, pi)
    acertos = 0
    acertos_tags = 0
    total = 0
    results = {}        # {w: [#acertos, #previsões, #padrao-ouro, precisao, cobertura, medida-F]}
    res_tags = {}       # {t: [#acertos, #previsões, #padrao-ouro, precisao, cobertura, medida-F]}
    word_tag = {}      #  {w: [#acertos na etiquetação, #erros na etiquetação]}

    for tag in etq.keys():
        res_tags[tag] = [0,0,0,0,0,0]
    
    with open(filename, "r", encoding="utf-8") as corpus, \
     open("predictions.txt", "w", encoding="utf-8") as f_pred:
        
        for sentence in parse_incr(corpus):
            
            tags = [token["upostag"] for token in sentence if isinstance(token["id"], int)]
            filter = [token["form"].lower() for token in sentence if isinstance(token["id"], int)]
            sentence = ["<s>"] + filter + ["<e>"]
            frase = [w if w in vocab else "<desc>" for w in filter]      

            f_pred.writelines(f"{t} " for t in tags)
            f_pred.write("\n")
            f_pred.writelines(f"{w} " for w in filter)
            f_pred.write("\n")

            tags_pred = hmm.best_tags(frase)
            
            for t_pred, t_gold, w in zip(tags_pred, tags, filter):
                res_tags[t_pred][1] += 1
                res_tags[t_gold][2] += 1
                if t_pred == t_gold:
                    res_tags[t_pred][0] += 1
                    acertos_tags += 1
                    word_tag.setdefault(w, [1,0])[0] += 1
                else:
                    word_tag.setdefault(w, [0,1])[1] += 1

            f_pred.writelines(f"{t} " for t in tags_pred)
            f_pred.write("\n")
            for w1, w2 in zip(sentence, sentence[1:]):
                w_pred = next_token(w1, count)
                f_pred.write(w_pred + " ")
                total += 1

                results.setdefault(w_pred, [0,0,0,0,0,0])[1] += 1
                results.setdefault(w2, [0,0,0,0,0,0])[2] += 1

                if w_pred == w2:
                    acertos += 1
                    results[w2][0] += 1
            f_pred.write("\n\n")
        
        for w in results:
            w_acertos = results[w][0]
            precisao = w_acertos / results[w][1] if results[w][1] != 0 else 0
            cobertura = w_acertos / results[w][2] if results[w][2] != 0 else 0
            medidaF = 2 * precisao * cobertura / (precisao + cobertura) if precisao + cobertura != 0 else 0
            
            results[w][3] = precisao
            results[w][4] = cobertura
            results[w][5] = medidaF

        for t in res_tags:
            t_acertos = res_tags[t][0]
            precisao = t_acertos / res_tags[t][1] if res_tags[t][1] != 0 else 0
            cobertura = t_acertos / res_tags[t][2] if res_tags[t][2] != 0 else 0
            medidaF = 2 * precisao * cobertura / (precisao + cobertura) if precisao + cobertura != 0 else 0
            
            res_tags[t][3] = precisao
            res_tags[t][4] = cobertura
            res_tags[t][5] = medidaF

        with open("results.txt", "w", encoding="utf-8") as f_res:

            f_res.write("RESULTADO P/ TOKENS:\n")
            f_res.write(f"Acurácia: {100 * acertos / total:.4f}%\n")
            size = len(results)
            f_res.write(f"Precisão média: {sum([results[w][3] for w in results if results[w][1] > 0]) / size:.4f}\n")
            f_res.write(f"Cobertura média: {sum([results[w][4] for w in results if results[w][2] > 0]) / size:.4f}\n")
            f_res.write(f"Medida-F média: {sum([results[w][5] for w in results if results[w][2] > 0]) / size:.4f}\n")
            f_res.write("\nTOP 100 TOKENS (na medida-F)\n")
            f_res.write(f"{'Token':15} {'Precisão':>10} {'Cobertura':>10} {'Medida-F':>10}\n")
            f_res.write("-" * 50 + "\n")
            for word, vals in sorted(results.items(), key=lambda x: x[1][5], reverse=True)[:100]:
                f_res.write(f"{word:15} {vals[3]:10.3f} {vals[4]:10.3f} {vals[5]:10.3f}\n")

            f_res.write("\n\nRESULTADO P/ TAGS:\n")
            f_res.write(f"Acurácia: {100 * acertos_tags / total:.4f}%\n")
            f_res.write(f"Precisão média: {sum([res_tags[t][3] for t in res_tags if res_tags[t][1] > 0]) / 17:.4f}\n")
            f_res.write(f"Cobertura média: {sum([res_tags[t][4] for t in res_tags if res_tags[t][2] > 0]) / 17:.4f}\n")
            f_res.write(f"Medida-F média: {sum([res_tags[t][5] for t in res_tags if res_tags[t][2] > 0]) / 17:.4f}\n")
            f_res.write("\nRANKING DE TAGS (na medida-F)\n")
            f_res.write(f"{'Token':15} {'Precisão':>10} {'Cobertura':>10} {'Medida-F':>10}\n")
            f_res.write("-" * 50 + "\n")
            for t, vals in sorted(res_tags.items(), key=lambda x: x[1][5], reverse=True)[:17]:
                f_res.write(f"{t:15} {vals[3]:10.3f} {vals[4]:10.3f} {vals[5]:10.3f}\n")
            f_res.write("\n50 TOKENS MAIS ERRADOS NA ETIQUETAGEM (em termos absolutos)\n")
            f_res.write(f"{'Token':15} {'Acertos':>10} {'Erros':>10}\n")
            f_res.write("-" * 50 + "\n")
            for w, vals in sorted(word_tag.items(), key=lambda x: x[1][1], reverse=True)[:50]:
                f_res.write(f"{w:15} {vals[0]:10.0f} {vals[1]:10.0f}\n")


corpus_dev = "pt_porttinari-ud-dev.conllu"      # Validação
corpus_test = "pt_porttinari-ud-test.conllu"    # Teste
corpus_train= "pt_porttinari-ud-train.conllu"   # Treinamento

etq ={"ADJ":0, "ADP":1, "ADV":2, "AUX":3, "CCONJ":4, "DET":5, "INTJ":6, "NOUN":7, "NUM":8, "PART":9, "PRON":10, "PROPN":11, "PUNCT":12, "SCONJ":13, "SYM":14, "VERB":15, "X":16}
etq_inv = {v: k for k, v in etq.items()}        # Inverso de etq: {i: TAG}

# etapa de treinamento
count, A_0, B_0, pi_0, obs = train(corpus_train)
vocab = list(set(obs))
vocab.append("<desc>")

# validação
validation(corpus_dev, count, B_0)

# laplace_smoothing(count, A_0, B_0)
normalize(count, A_0, B_0)

# A, B, pi = baum_welch(obs, A_0, B_0, pi_0)

evaluation(corpus_test, count, A_0, B_0, pi_0)