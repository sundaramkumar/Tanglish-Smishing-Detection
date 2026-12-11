"""False-positive experiments with benign Tanglish messages (Experiments 4-6).

A separate script: audit.py, experiments.py and their results are unchanged.
Run src/audit.py and src/align_translations.py first.

Benign Tanglish data
  data/tanglish_ham_translations.csv holds Tanglish translations of the UCI ham
  (legitimate) messages. Because the models train on UCI, each translation is
  tested only by a model that did not see its English original:
    - UCI ham is cut into 5 contiguous blocks in file order;
    - for block k, every UCI ham text that occurs in block k is removed from
      training, and only translations whose original lies in block k are tested;
    - translations of those same texts elsewhere in the file are also kept out
      of training (UCI repeats some messages, e.g. "Sorry, I'll call later");
    - translations within EDGE rows of a block boundary are not tested, so the
      small shifts left by split messages cannot leak an original into training.

Experiments (5 folds = 5 blocks, results averaged)
  4  UCI only. False-positive rate (FPR) on English ham vs. Tanglish ham.
  5  UCI + all Tanglish scams (groups A, B, C, D). FPR again: does the model now
     flag ordinary Tanglish?
  6  Held-out scam group g (A, B or D) x 5 blocks, two training sets:
       scams only:   UCI + Tanglish scams except g
       with benign:  UCI + Tanglish scams except g + Tanglish ham outside block k
     Reports recall on g, Tanglish FPR and English FPR for both.

Outputs: results/benign_results.json, results/benign_tables.md
Run:     python3 src/benign_experiments.py
"""
import json
import warnings

import numpy as np
import pandas as pd

from common import AUDIT_CSV, DATA, DECISIONS_CSV, RESULTS, load_uci, models
from experiments import INDIAN_GROUPS, wilson

warnings.filterwarnings("ignore")
ALIGN_CSV = RESULTS / "tanglish_ham_alignment.csv"
N_BLOCKS, EDGE = 5, 20


def load_all():
    u = load_uci()
    ud = load_uci(dedup=True)
    H = u[u.label == "ham"].reset_index(drop=True)          # UCI ham in file order
    t = pd.read_csv(AUDIT_CSV)
    removed = pd.read_csv(DECISIONS_CSV).query("decision == 'remove'").id.tolist()
    t = t.drop_duplicates("message")
    t = t[~t.id.isin(removed)]
    pos = dict(zip(ud.msg, ud.index))
    c = t[(t.group == "C_uci") & (t.uci_idx >= 0) & (t.uci_label == "spam")]
    c = c.assign(ud_idx=[pos[u.msg[int(i)]] for i in c.uci_idx]).drop_duplicates("ud_idx")
    scams = {g: t[t.group == g] for g in INDIAN_GROUPS}
    scams["C_uci"] = c

    a = pd.read_csv(ALIGN_CSV)
    # split pieces left unmatched take the position of the nearest matched neighbour
    p = a.uci_ham_position.replace(-1, np.nan)
    a["pos"] = p.ffill().fillna(p.bfill()).astype(int)
    a["orig"] = [H.msg[i] for i in a.pos]                    # English original of each translation
    a = a.drop_duplicates("message")
    a = a[~a.message.isin(set(t.message))]                   # never test a text also used as a scam
    return ud, H, scams, a


def block_of(position, n):
    return np.minimum(position * N_BLOCKS // n, N_BLOCKS - 1)


def folds(ud, H, a):
    """Yield (k, train_ham_texts_excluded, tanglish_test, english_test) per block."""
    nH = len(H)
    bounds = [round(k * nH / N_BLOCKS) for k in range(N_BLOCKS + 1)]
    H = H.assign(block=block_of(np.arange(nH), nH))
    a = a.assign(block=block_of(a.pos.values, nH))
    for k in range(N_BLOCKS):
        held_texts = set(H.msg[H.block == k])
        lo, hi = bounds[k], bounds[k + 1]
        inner = (a.block == k) & (a.pos >= lo + EDGE) & (a.pos < hi - EDGE)
        # training translations exclude any sentence that also occurs in block k (UCI repeats some texts)
        train = a[(a.block != k) & ~a.orig.isin(held_texts)]
        yield k, held_texts, a[inner], train, ud[(ud.y == 0) & ud.msg.isin(held_texts)]


def rate(pred):
    x, n = int(np.sum(pred)), len(pred)
    return x, n


def summarise(acc):
    """acc: list of (flagged, n) per fold -> pooled rate and interval."""
    x, n = sum(f for f, _ in acc), sum(m for _, m in acc)
    return dict(flagged=x, n=n, rate=x / n if n else float("nan"), ci95=wilson(x, n))


def main():
    ud, H, scams, a = load_all()
    all_scams = pd.concat(scams.values())
    R = {"setup": dict(blocks=N_BLOCKS, edge=EDGE, tanglish_ham_rows=len(a))}
    names = list(models())
    e4 = {m: dict(en=[], ta=[]) for m in names}
    e5 = {m: dict(en=[], ta=[]) for m in names}
    e6 = {g: {m: {s: dict(rec=[], ta=[], en=[]) for s in ("scams_only", "with_benign")}
              for m in names} for g in INDIAN_GROUPS}
    tested = 0
    for k, held, ta_test, ta_train, en_test in folds(ud, H, a):
        tested += len(ta_test)
        base = ud[~((ud.y == 0) & ud.msg.isin(held))]            # UCI without block-k ham
        print(f"Block {k + 1}/{N_BLOCKS}: train UCI {len(base)}, test {len(ta_test)} Tanglish ham, "
              f"{len(en_test)} English ham", flush=True)
        for m in names:
            # Experiment 4: UCI only
            mdl = models()[m].fit(base.msg, base.y)
            e4[m]["en"].append(rate(mdl.predict(en_test.msg)))
            e4[m]["ta"].append(rate(mdl.predict(ta_test.message)))
            # Experiment 5: UCI + all Tanglish scams
            X = pd.concat([base.msg, all_scams.message])
            y = np.r_[base.y.values, np.ones(len(all_scams), int)]
            mdl = models()[m].fit(X, y)
            e5[m]["en"].append(rate(mdl.predict(en_test.msg)))
            e5[m]["ta"].append(rate(mdl.predict(ta_test.message)))
            # Experiment 6: hold out one Indian-pattern group
            for g in INDIAN_GROUPS:
                add = pd.concat([scams[h] for h in scams if h != g])
                for setting in ("scams_only", "with_benign"):
                    X = [base.msg, add.message]
                    y = [base.y.values, np.ones(len(add), int)]
                    if setting == "with_benign":
                        X.append(ta_train.message)
                        y.append(np.zeros(len(ta_train), int))
                    mdl = models()[m].fit(pd.concat(X), np.concatenate(y))
                    d = e6[g][m][setting]
                    d["rec"].append(rate(mdl.predict(scams[g].message)))
                    d["ta"].append(rate(mdl.predict(ta_test.message)))
                    d["en"].append(rate(mdl.predict(en_test.msg)))
    R["setup"]["tanglish_ham_tested"] = tested
    R["exp4"] = {m: {k: summarise(v) for k, v in d.items()} for m, d in e4.items()}
    R["exp5"] = {m: {k: summarise(v) for k, v in d.items()} for m, d in e5.items()}
    R["exp6"] = {g: {m: {s: {k: summarise(v) for k, v in dd.items()} for s, dd in d.items()}
                     for m, d in gd.items()} for g, gd in e6.items()}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "benign_results.json").write_text(json.dumps(R, indent=1))
    write_tables(R)
    print((RESULTS / "benign_tables.md").read_text())


def pct(d):
    return f"{100 * d['rate']:.1f}%"


def pci(d):
    return f"{100 * d['rate']:.1f}% [{d['ci95'][0]}-{d['ci95'][1]}]"


def write_tables(R):
    s = R["setup"]
    L = ["# Benign Tanglish results (generated by src/benign_experiments.py)\n",
         f"Tanglish ham tested: {s['tanglish_ham_tested']} (of {s['tanglish_ham_rows']}), "
         f"{s['blocks']} blocks, edge {s['edge']} rows. Each message is tested by a model that did not "
         "train on its English original. Rates are pooled over blocks, with 95% Wilson intervals.\n",
         "## Experiment 4: false-positive rate, trained on UCI only\n",
         "| Model | English ham FPR | Tanglish ham FPR |", "|---|---|---|"]
    for m, d in R["exp4"].items():
        L.append(f"| {m} | {pci(d['en'])} | {pci(d['ta'])} |")
    L += ["", "## Experiment 5: false-positive rate after adding all Tanglish scams to training\n",
          "| Model | English ham FPR | Tanglish ham FPR |", "|---|---|---|"]
    for m, d in R["exp5"].items():
        L.append(f"| {m} | {pci(d['en'])} | {pci(d['ta'])} |")
    L += ["", "## Experiment 6: held-out scam group, with and without benign Tanglish in training\n",
          "| Held-out group | Model | Recall (scams only) | Tanglish FPR (scams only) | "
          "Recall (with benign) | Tanglish FPR (with benign) | English FPR (with benign) |",
          "|---|---|---|---|---|---|---|"]
    for g, gd in R["exp6"].items():
        for m, d in gd.items():
            a, b = d["scams_only"], d["with_benign"]
            L.append(f"| {g} | {m} | {pct(a['rec'])} | {pct(a['ta'])} | {pct(b['rec'])} | "
                     f"{pct(b['ta'])} | {pct(b['en'])} |")
    (RESULTS / "benign_tables.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
