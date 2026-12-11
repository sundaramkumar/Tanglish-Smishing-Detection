"""Link each benign Tanglish message to the UCI ham message it translates.

The benign Tanglish set (data/tanglish_ham_translations.csv) consists of
Tanglish translations of the UCI SMS Spam Collection ham messages, in the same
order as the UCI file with small shifts. To test fairly, every Tanglish message
must be scored only by a model that did not train on its English original, so
the original has to be known. This script finds it.

Method
  1. TF-IDF similarity between each translation and each UCI ham message, using
     the English words, names and numbers a translation keeps.
  2. An order-preserving alignment (banded dynamic programming, band +-60 rows)
     that picks the highest-scoring one-to-one matching while keeping the order.
     Rows with no shared words are placed by their neighbours.
  3. A check against confident text matches (high similarity, clear winner).

Output
  results/tanglish_ham_alignment.csv   id, message, uci_ham_position, uci_text,
                                       similarity (rows left unmatched get -1)
  results/alignment_summary.json

Run:  python3 src/align_translations.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from common import DATA, RESULTS, load_uci

HAM_CSV = DATA / "tanglish_ham_translations.csv"
ALIGN_CSV = RESULTS / "tanglish_ham_alignment.csv"
BAND, EPS = 60, 0.01


def load_ham_translations():
    return pd.read_csv(HAM_CSV, encoding="utf-8-sig")


def align(S, band=BAND, eps=EPS):
    """Order-preserving 1:1 alignment maximising total similarity (banded DP)."""
    nT, nH = S.shape
    W, NEG = 2 * band + 1, -1e9
    M = np.full((nT + 1, W), NEG)
    P = np.zeros((nT + 1, W), np.int8)  # 1 match, 2 skip translation, 3 skip UCI row

    def col(i, j):
        return j - i + band

    for j in range(0, band + 1):
        M[0, col(0, j)] = 0
        P[0, col(0, j)] = 3
    for i in range(1, nT + 1):
        for j in range(max(0, i - band), min(nH, i + band) + 1):
            best, arg = NEG, 0
            if j >= 1 and 0 <= col(i - 1, j - 1) < W and M[i - 1, col(i - 1, j - 1)] > NEG / 2:
                s = M[i - 1, col(i - 1, j - 1)] + S[i - 1, j - 1] + eps
                if s > best:
                    best, arg = s, 1
            if 0 <= col(i - 1, j) < W and M[i - 1, col(i - 1, j)] > NEG / 2:
                s = M[i - 1, col(i - 1, j)]
                if s > best:
                    best, arg = s, 2
            if j >= 1 and 0 <= col(i, j - 1) < W and M[i, col(i, j - 1)] > NEG / 2:
                s = M[i, col(i, j - 1)]
                if s > best:
                    best, arg = s, 3
            M[i, col(i, j)], P[i, col(i, j)] = best, arg
    i = nT
    j = max(range(max(0, nT - band), min(nH, nT + band) + 1), key=lambda jj: M[nT, col(nT, jj)])
    match = -np.ones(nT, int)
    while i > 0:
        a = P[i, col(i, j)]
        if a == 1:
            match[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif a == 2:
            i -= 1
        else:
            j -= 1
    return match


def main():
    RESULTS.mkdir(exist_ok=True)
    T = load_ham_translations()
    u = load_uci()
    H = u[u.label == "ham"].reset_index(drop=True)   # original file order, duplicates kept

    vec = TfidfVectorizer(token_pattern=r"[a-z]{3,}|\d{2,}").fit(pd.concat([H.msg, T.message]))
    S = (vec.transform(T.message) @ vec.transform(H.msg).T).toarray()
    match = align(S)

    best, bs = S.argmax(1), S.max(1)
    second = np.sort(S, 1)[:, -2]
    conf = np.where((bs > 0.35) & (bs - second > 0.15))[0]
    agree = [match[i] >= 0 and H.msg[match[i]] == H.msg[best[i]] for i in conf]

    out = T[["id", "message"]].copy()
    out["uci_ham_position"] = match
    out["uci_text"] = [H.msg[j] if j >= 0 else "" for j in match]
    out["similarity"] = [round(float(S[i, j]), 3) if j >= 0 else 0.0 for i, j in enumerate(match)]
    out.to_csv(ALIGN_CSV, index=False)

    summary = dict(translations=len(T), matched=int((match >= 0).sum()), unmatched=int((match < 0).sum()),
                   confident_checks=len(conf), agreement_with_confident=round(float(np.mean(agree)), 3))
    (RESULTS / "alignment_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"Translations: {summary['translations']}  matched: {summary['matched']}  "
          f"unmatched: {summary['unmatched']}")
    print(f"Agreement with confident text matches: {summary['agreement_with_confident']:.1%} "
          f"({sum(agree)}/{len(conf)})")


if __name__ == "__main__":
    main()
