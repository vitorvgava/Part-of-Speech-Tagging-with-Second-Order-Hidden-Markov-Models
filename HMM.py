import numpy as np

class HMM:
    def __init__(self, A, B, state_names, vocabulary, pi=None):
        self.A = A
        self.B = B
        self.names = state_names
        self.V = vocabulary
        if pi is not None:
            self.pi = pi
        else:
            self.pi = self.state_probs()  

    def state_probs(self):
        n = len(self.names)
        lhs = np.zeros((n, n))
        rhs = np.zeros(n)
        # Construir matriz lhs a partir de dicionário A
        for i, si in enumerate(self.names):
            for j, sj in enumerate(self.names):
                lhs[i, j] = self.A.get(sj, {}).get(si, 0)
        # Ajustes para resolver sistema
        for i in range(n):
            lhs[i, i] -= 1
        lhs[-1, :] = 1
        rhs[-1] = 1
        sol = np.linalg.solve(lhs, rhs)
        return sol.tolist()

    def best_tags(self, sentence):
        n = len(self.names)
        m = len(sentence)
        treliss = [ [(0, -1) for _ in range(m)] for _ in range(n) ]

        for i, si in enumerate(self.names):
            treliss[i][0] = self.pi[i] * self.B.get(si, {}).get(sentence[0], 0), -1

        for t in range(1, m):
            self.viterbi_step(t, treliss, sentence)

        tags = self.extract_viterbi_labels(treliss)
        return tags

    def viterbi_step(self, t, tr, sentence):
        n = len(self.names)
        for j, sj in enumerate(self.names):
            candidates = []
            for i, si in enumerate(self.names):
                # A[i][j] e B[j][obs] com 0 se não existir
                a_prob = self.A.get(si, {}).get(sj, 0)
                b_prob = self.B.get(sj, {}).get(sentence[t], 0)
                candidates.append(tr[i][t-1][0] * a_prob * b_prob)
            ind_max = np.argmax(candidates)
            tr[j][t] = candidates[ind_max], ind_max

    def extract_viterbi_labels(self, tr):
        n = len(tr)
        m = len(tr[0])
        candidates = [tr[i][-1][0] for i in range(n)]
        ind = np.argmax(candidates)
        tags = []
        for t in range(m-1, -1, -1):
            tags = [self.names[ind]] + tags
            ind = tr[ind][t][1]
        return tags

if __name__ == "__main__":

    etiquetas = ["N", "V", "D"]
    vocabulario = ["a", "beijou", "mocinha", "o", "pulo", "salto", "vilão"]

    A = {
        "N": {"N":0.3, "V":0.6, "D":0.1},
        "V": {"N":0.1, "V":0.3, "D":0.6},
        "D": {"N":0.8, "V":0.1, "D":0.1}
    }

    B = {
        "N": {"a":0.01, "beijou":0.01, "mocinha":0.05, "o":0.01, "pulo":0.05, "salto":0.04, "vilão":0.05},
        "V": {"a":0.01, "beijou":0.10, "mocinha":0.01, "o":0.01, "pulo":0.04, "salto":0.05, "vilão":0.01},
        "D": {"a":0.40, "beijou":0.01, "mocinha":0.01, "o":0.01, "pulo":0.01, "salto":0.01, "vilão":0.01}
    }

    frase = ["o", "vilão", "beijou", "a", "mocinha"]

    hmm = HMM(A, B, etiquetas, vocabulario)
    tags = hmm.best_tags(frase)
    print(tags)
