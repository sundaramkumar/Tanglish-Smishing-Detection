"""MuRIL transformer baseline for the Tanglish smishing study.

A separate script: it does not change audit.py, experiments.py or their
results. It repeats Experiments 1-3 with a fine-tuned transformer instead of
the TF-IDF classifiers, so the two sets of numbers can be compared directly.

Model
  google/muril-base-cased (Google). MuRIL was pre-trained on 17 Indian
  languages, including transliterated (Roman-script) text, so it has seen
  Tamil written in English letters, which mBERT has not.

Experiments (same splits and test sets as experiments.py)
  1  5-fold CV on UCI; recall on English UCI spam vs. its Tanglish translation
  2  train on all UCI; recall on groups A (seed), B (call scripts), D (templates)
  3  add Tanglish scams to training, hold out one group, measure held-out recall
     and the four benign probes
  4-6  false-positive rates on benign Tanglish (translations of UCI ham), with the
     same leak-free blocks as src/benign_experiments.py. To keep the run time
     reasonable MuRIL uses block 1 only (--blocks 1,2,... for more); the word
     SVM is rerun on the same block(s) so the two are compared like for like.
       4  UCI only
       5  UCI + all Tanglish scams
       6  one scam group held out, trained without / with benign Tanglish
     Needs results/tanglish_ham_alignment.csv (python3 src/align_translations.py).
  Optional: --benign-csv FILE  adds a false-positive rate on benign Tanglish
  messages (a CSV with a "message" column) to Experiments 2 and 3. Use it only
  for messages that are NOT translations of UCI messages: a translation of a
  UCI message the model trained on would leak. data/tanglish_ham_translations.csv
  is such a set; evaluate it with src/benign_experiments.py instead.

Before running
  python3 src/audit.py          (creates results/audit_rows.csv)
  pip install -r requirements-muril.txt

Run
  python3 src/muril_experiments.py                 full run (17 fine-tuning runs)
  python3 src/muril_experiments.py --quick         1 CV fold, 1 epoch: a fast check
  python3 src/muril_experiments.py --experiments 2,3
  python3 src/muril_experiments.py --experiments 6 --groups A   (one Exp. 6 group)

Outputs (in results/)
  muril_results.json   every number
  muril_tables.md      tables in the paper's layout, with the TF-IDF SVM
                       results alongside when results/results.json exists

Runs on Apple-silicon GPUs (mps), NVIDIA GPUs (cuda) or CPU. The first run
downloads the model (about 950 MB) from Hugging Face.

Resuming
  Results are saved after every training run in results/muril_progress.json.
  If the run is interrupted (Ctrl+C, power cut), start the same command again:
  finished training runs are skipped and the run continues from the next one.
  --restart ignores saved progress. Changing the model or training settings
  also starts afresh (the old progress file is kept as a backup).
"""
import argparse
import json
import math
import os
import random
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from common import AUDIT_CSV, DECISIONS_CSV, RESULTS, SEED, load_uci
from common import models as classical_models
from experiments import INDIAN_GROUPS, scam_type, wilson

warnings.filterwarnings("ignore")


# ----------------------------------------------------------------- helpers
def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Progress:
    """Saves the result of each finished training run so an interrupted run can resume."""

    def __init__(self, path, signature, restart=False):
        self.path, self.signature, self.data = path, signature, {}
        if path.exists() and not restart:
            saved = json.loads(path.read_text())
            if saved.get("signature") == signature:
                self.data = saved.get("units", {})
                if self.data:
                    print(f"Resuming: {len(self.data)} finished training run(s) found in {path.name}", flush=True)
            else:
                backup = path.with_suffix(".old.json")
                os.replace(path, backup)
                print(f"Settings changed; previous progress kept as {backup.name}. Starting afresh.", flush=True)

    def done(self, key):
        return key in self.data

    def get(self, key):
        return self.data[key]

    def put(self, key, value):
        self.data[key] = value
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"signature": self.signature, "units": self.data}, indent=1, default=float))
        os.replace(tmp, self.path)          # atomic: a power cut never leaves a half-written file


class Classifier:
    """Fine-tunes a fresh copy of the pre-trained model for each experiment."""

    def __init__(self, args, device):
        self.args, self.device = args, device
        self.tok = AutoTokenizer.from_pretrained(args.model)

    def _encode(self, texts):
        enc = self.tok(list(map(str, texts)), truncation=True, max_length=self.args.max_len)
        return [{k: enc[k][i] for k in enc} for i in range(len(texts))]

    def _loader(self, texts, labels=None, shuffle=False, batch_size=None):
        items = self._encode(texts)
        if labels is not None:
            for it, y in zip(items, labels):
                it["labels"] = int(y)

        def collate(batch):
            return self.tok.pad(batch, return_tensors="pt")

        g = torch.Generator()
        g.manual_seed(self.args.seed)
        return DataLoader(items, batch_size=batch_size or self.args.batch_size,
                          shuffle=shuffle, collate_fn=collate, generator=g)

    def fit(self, texts, labels, tag=""):
        set_seed(self.args.seed)
        labels = np.asarray(labels, int)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.args.model, num_labels=2).to(self.device)
        # balanced class weights, as class_weight="balanced" in experiments.py
        counts = np.bincount(labels, minlength=2)
        w = torch.tensor(len(labels) / (2 * np.maximum(counts, 1)), dtype=torch.float, device=self.device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=w)

        dl = self._loader(texts, labels, shuffle=True)
        steps = len(dl) * self.args.epochs
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.args.lr, weight_decay=0.01)
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        self.model.train()
        t0, step = time.time(), 0
        for ep in range(self.args.epochs):
            for batch in dl:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                y = batch.pop("labels")
                loss = loss_fn(self.model(**batch).logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                if step % 50 == 0 or step == steps:
                    print(f"    {tag} epoch {ep + 1}/{self.args.epochs} step {step}/{steps} "
                          f"loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
        return self

    @torch.no_grad()
    def proba(self, texts):
        """Probability of the scam/spam class for each text."""
        if len(texts) == 0:
            return np.array([])
        self.model.eval()
        out = []
        for batch in self._loader(texts, batch_size=64):
            batch = {k: v.to(self.device) for k, v in batch.items()}
            out.append(torch.softmax(self.model(**batch).logits, -1)[:, 1].float().cpu().numpy())
        return np.concatenate(out)

    def predict(self, texts):
        return (self.proba(texts) >= 0.5).astype(int)

    def release(self):
        del self.model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "mps":
            torch.mps.empty_cache()


# ----------------------------------------------------------------- data
def load_data(benign_csv):
    ud = load_uci(dedup=True)
    u = load_uci()
    t = pd.read_csv(AUDIT_CSV)
    decisions = pd.read_csv(DECISIONS_CSV)
    removed = decisions.loc[decisions.decision == "remove", "id"].tolist()
    t = t.drop_duplicates("message")
    probes = t[t.id.isin(removed)].sort_values("id")
    t = t[~t.id.isin(removed)]
    pos = dict(zip(ud.msg, ud.index))
    c = t[(t.group == "C_uci") & (t.uci_idx >= 0) & (t.uci_label == "spam")]
    c = c.assign(ud_idx=[pos[u.msg[int(i)]] for i in c.uci_idx]).drop_duplicates("ud_idx")
    benign = None
    if benign_csv:
        benign = pd.read_csv(benign_csv, encoding="utf-8-sig")
        if "message" not in benign.columns:
            raise SystemExit(f"{benign_csv} needs a 'message' column")
        benign = benign.drop_duplicates("message")
        from common import DATA
        trans = DATA / "tanglish_ham_translations.csv"
        if trans.exists() and benign.message.isin(set(pd.read_csv(trans).message)).mean() > 0.5:
            raise SystemExit("This file looks like the Tanglish translations of UCI ham. Their English "
                             "originals are in the training data, so the test would leak. "
                             "Use src/benign_experiments.py for this set.")
        overlap = benign.message.isin(set(ud.msg)).sum()
        if overlap:
            raise SystemExit(f"{overlap} benign messages are identical to UCI training messages; "
                             "they would leak into training. Remove them first.")
    return ud, t, c, probes, benign


def fpr_on(clf, benign):
    if benign is None:
        return None
    p = clf.predict(benign.message.tolist())
    x, n = int(p.sum()), len(p)
    return dict(flagged=x, n=n, fpr=x / n, ci95=wilson(x, n))


# ----------------------------------------------------------------- experiments
def experiment1(args, clf, ud, c, prog):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    acc = dict(en_f1=[], en_fpr=[], en_rec=[], ta_rec=[], n_pairs=[])
    for f, (tr, te) in enumerate(skf.split(ud.msg, ud.y)):
        if f >= args.folds:
            break
        key = f"exp1/fold{f + 1}"
        if prog.done(key):
            print(f"  Experiment 1, fold {f + 1}/{args.folds}: already done, skipping", flush=True)
        else:
            print(f"  Experiment 1, fold {f + 1}/{args.folds}", flush=True)
            cp = c[c.ud_idx.isin(set(te))]
            clf.fit(ud.msg[tr].tolist(), ud.y[tr].values, tag=f"fold {f + 1}")
            pe, ye = clf.predict(ud.msg[te].tolist()), ud.y[te].values
            prog.put(key, dict(en_f1=float(f1_score(ye, pe)),
                               en_fpr=float(((pe == 1) & (ye == 0)).sum() / (ye == 0).sum()),
                               en_rec=float(clf.predict(ud.msg[cp.ud_idx].tolist()).mean()),
                               ta_rec=float(clf.predict(cp.message.tolist()).mean()),
                               n_pairs=int(len(cp))))
            clf.release()
        for k, v in prog.get(key).items():
            acc[k].append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()} | {"folds_run": len(acc["en_f1"])}


def experiment2(args, clf, ud, t, probes, benign, prog):
    if prog.done("exp2"):
        print("  Experiment 2: already done, skipping", flush=True)
        return prog.get("exp2")
    print("  Experiment 2: train on all UCI", flush=True)
    clf.fit(ud.msg.tolist(), ud.y.values, tag="exp2")
    ind = t[t.group.isin(INDIAN_GROUPS)]
    p = clf.predict(ind.message.tolist())
    out = {}
    for g in INDIAN_GROUPS + ["all"]:
        mask = np.ones(len(ind), bool) if g == "all" else (ind.group == g).values
        x, n = int(p[mask].sum()), int(mask.sum())
        out[g] = dict(caught=x, n=n, recall=x / n, ci95=wilson(x, n))
    ab = ind[ind.group != "D_template"].assign(pred=p[(ind.group != "D_template").values])
    ab["type"] = ab.scam_category.map(scam_type)
    out["by_type"] = (ab.groupby("type").agg(n=("message", "size"), recall=("pred", "mean"))
                      .sort_values("n", ascending=False).reset_index().to_dict("records"))
    pp = clf.proba(probes.message.tolist())
    out["probes"] = dict(ids=probes.id.tolist(), scam_probability=[round(float(x), 3) for x in pp],
                         flagged=int((pp >= 0.5).sum()))
    out["benign_tanglish"] = fpr_on(clf, benign)
    clf.release()
    out = json.loads(json.dumps(out, default=float))
    prog.put("exp2", out)
    return out


def experiment3(args, clf, ud, t, c, probes, benign, prog):
    pools = {"A_seed": t[t.group == "A_seed"], "B_callscript": t[t.group == "B_callscript"],
             "D_template": t[t.group == "D_template"], "C_uci": c}
    out = {}
    for held in INDIAN_GROUPS:
        if prog.done(f"exp3/{held}"):
            print(f"  Experiment 3: hold out {held}: already done, skipping", flush=True)
            out[held] = prog.get(f"exp3/{held}")
            continue
        print(f"  Experiment 3: hold out {held}", flush=True)
        add = pd.concat([pools[g] for g in pools if g != held])
        X = pd.concat([ud.msg, add.message]).tolist()
        y = np.r_[ud.y.values, np.ones(len(add), int)]
        clf.fit(X, y, tag=f"exp3 {held}")
        pp = clf.proba(probes.message.tolist())
        out[held] = dict(recall=float(clf.predict(pools[held].message.tolist()).mean()),
                         probes_flagged=int((pp >= 0.5).sum()),
                         probe_scam_probability=[round(float(x), 3) for x in pp],
                         benign_tanglish=fpr_on(clf, benign))
        clf.release()
        prog.put(f"exp3/{held}", json.loads(json.dumps(out[held], default=float)))
    return out


def exp6_groups(args):
    """Scam groups held out in Experiment 6, from --groups (letters A, B, D)."""
    wanted = {x.strip().upper()[:1] for x in args.groups.split(",") if x.strip()}
    return [g for g in INDIAN_GROUPS if g[0] in wanted]


def experiments456(args, clf, prog, exps):
    """Benign Tanglish false-positive experiments on the selected block(s)."""
    from benign_experiments import load_all, folds
    ud, H, scams, a = load_all()
    all_scams = pd.concat(scams.values())
    blocks = {int(b) - 1 for b in args.blocks.split(",")}
    out = {"blocks": sorted(b + 1 for b in blocks)}
    acc = {}

    for k, held, ta_test, ta_train, en_test in folds(ud, H, a):
        if k not in blocks:
            continue
        base = ud[~((ud.y == 0) & ud.msg.isin(held))]
        print(f"  Experiments 4-6, block {k + 1}: {len(ta_test)} Tanglish ham, {len(en_test)} English ham",
              flush=True)
        runs = []
        if 4 in exps:
            runs.append(("exp4", base.msg, base.y.values))
        if 5 in exps:
            runs.append(("exp5", pd.concat([base.msg, all_scams.message]),
                         np.r_[base.y.values, np.ones(len(all_scams), int)]))
        for g in (exp6_groups(args) if 6 in exps else []):
            sc = pd.concat([scams[h] for h in scams if h != g])
            runs.append((f"exp6/{g}/scams_only", pd.concat([base.msg, sc.message]),
                         np.r_[base.y.values, np.ones(len(sc), int)]))
            runs.append((f"exp6/{g}/with_benign", pd.concat([base.msg, sc.message, ta_train.message]),
                         np.r_[base.y.values, np.ones(len(sc), int), np.zeros(len(ta_train), int)]))
        for key, X, y in runs:
            unit = f"exp456/block{k + 1}/{key}"
            if prog.done(unit):
                print(f"    {key} block {k + 1}: already done, skipping", flush=True)
            else:
                g = key.split("/")[1] if key.startswith("exp6") else None
                svm = classical_models()["SVM (word)"].fit(X, y)
                clf.fit(X.tolist(), y, tag=f"{key} block {k + 1}")
                counts = {}
                for name, predict in (("MuRIL", clf.predict), ("SVM (word)", lambda t: svm.predict(t))):
                    tests = [("en_fpr", en_test.msg), ("ta_fpr", ta_test.message)]
                    if g:
                        tests.append(("recall", scams[g].message))
                    for metric, texts in tests:
                        pred = predict(texts.tolist())
                        counts[f"{metric}|{name}"] = [int(np.sum(pred)), len(pred)]
                prog.put(unit, counts)
                clf.release()
            for mk, (x, n) in prog.get(unit).items():
                metric, name = mk.split("|")
                a_ = acc.setdefault((f"{key}/{metric}", name), [0, 0])
                acc[(f"{key}/{metric}", name)] = [a_[0] + x, a_[1] + n]
    for (key, name), (x, n) in acc.items():
        out.setdefault(key, {})[name] = dict(flagged=x, n=n, rate=x / n, ci95=wilson(x, n))
    return out


# ----------------------------------------------------------------- report
def pct(v):
    return f"{100 * v:.1f}%"


def write_tables(R):
    svm = None
    p = RESULTS / "results.json"
    if p.exists():
        svm = json.loads(p.read_text())
    L = ["# MuRIL results (generated by src/muril_experiments.py)\n",
         f"Model: {R['config']['model']} | epochs {R['config']['epochs']} | lr {R['config']['lr']} | "
         f"batch {R['config']['batch_size']} | max length {R['config']['max_len']} | "
         f"seed {R['config']['seed']} | device {R['config']['device']}\n"]
    if "exp1" in R:
        e = R["exp1"]
        L += [f"## Experiment 1: paired English and Tanglish versions (CV folds run: {e['folds_run']})\n",
              "| Model | UCI F1 | UCI ham FPR | Recall, English | Recall, Tanglish | Change (points) |",
              "|---|---|---|---|---|---|",
              f"| MuRIL | {e['en_f1']:.3f} | {100 * e['en_fpr']:.2f}% | {pct(e['en_rec'])} | "
              f"{pct(e['ta_rec'])} | {100 * (e['ta_rec'] - e['en_rec']):+.1f} |"]
        if svm:
            s = svm["exp1"]["SVM (word)"]
            L.append(f"| SVM (word), for comparison | {s['en_f1']:.3f} | {100 * s['en_fpr']:.2f}% | "
                     f"{pct(s['en_rec'])} | {pct(s['ta_rec'])} | {100 * (s['ta_rec'] - s['en_rec']):+.1f} |")
        L.append("")
    if "exp2" in R:
        e = R["exp2"]
        L += ["## Experiment 2: Indian-pattern Tanglish scams, trained on UCI only (95% Wilson interval)\n",
              "| Model | A. Seed | B. Call scripts | D. Templates | All |", "|---|---|---|---|---|"]

        def row(name, d):
            return (f"| {name} | " + " | ".join(
                f"{pct(d[g]['recall'])} [{d[g]['ci95'][0]}-{d[g]['ci95'][1]}] ({d[g]['caught']}/{d[g]['n']})"
                for g in INDIAN_GROUPS + ["all"]) + " |")
        L.append(row("MuRIL", e))
        if svm:
            L.append(row("SVM (word), for comparison", svm["exp2"]["SVM (word)"]))
        L += ["", "Recall by scam type (groups A and B):\n", "| Scam type | Messages | MuRIL |", "|---|---|---|"]
        L += [f"| {r['type']} | {r['n']} | {pct(r['recall'])} |" for r in e["by_type"]]
        L += ["", f"Benign probes {e['probes']['ids']}: scam probability {e['probes']['scam_probability']} "
                  f"(flagged {e['probes']['flagged']} of 4)"]
        if e["benign_tanglish"]:
            b = e["benign_tanglish"]
            L.append(f"\nBenign Tanglish false-positive rate: {pct(b['fpr'])} "
                     f"[{b['ci95'][0]}-{b['ci95'][1]}] ({b['flagged']}/{b['n']})")
        L.append("")
    if "exp3" in R:
        L += ["## Experiment 3: Tanglish scams added to training, one group held out\n",
              "| Held-out group | MuRIL recall | Probes flagged (of 4) | Probe scam probabilities | Benign Tanglish FPR |",
              "|---|---|---|---|---|"]
        for g, v in R["exp3"].items():
            b = v["benign_tanglish"]
            L.append(f"| {g} | {pct(v['recall'])} | {v['probes_flagged']} | {v['probe_scam_probability']} | "
                     + (f"{pct(b['fpr'])} ({b['flagged']}/{b['n']})" if b else "not measured") + " |")
        L.append("")
    if "exp456" in R:
        e = R["exp456"]
        L += [f"## Experiments 4-6: benign Tanglish, block(s) {e['blocks']} (MuRIL vs word SVM, same data)\n",
              "| Setting | Model | English ham FPR | Tanglish ham FPR | Held-out recall |", "|---|---|---|---|---|"]
        keys = ["exp4", "exp5"] + [f"exp6/{g}/{s}" for g in INDIAN_GROUPS for s in ("scams_only", "with_benign")]
        for key in keys:
            if f"{key}/en_fpr" not in e:
                continue
            for name in ("MuRIL", "SVM (word)"):
                en, ta = e[f"{key}/en_fpr"][name], e[f"{key}/ta_fpr"][name]
                rc = e.get(f"{key}/recall", {}).get(name)
                L.append(f"| {key} | {name} | {pct(en['rate'])} ({en['flagged']}/{en['n']}) | "
                         f"{pct(ta['rate'])} ({ta['flagged']}/{ta['n']}) | "
                         + (f"{pct(rc['rate'])} ({rc['flagged']}/{rc['n']})" if rc else "-") + " |")
        L.append("")
    (RESULTS / "muril_tables.md").write_text("\n".join(L) + "\n")


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="google/muril-base-cased")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--folds", type=int, default=5, help="CV folds to run in Experiment 1 (1-5)")
    ap.add_argument("--experiments", default="1,2,3,4,5,6")
    ap.add_argument("--blocks", default="1", help="benign blocks (1-5) for Experiments 4-6")
    ap.add_argument("--groups", default="A,B,D",
                    help="scam groups held out in Experiment 6 (A, B, D); e.g. --groups A to run one at a time")
    ap.add_argument("--benign-csv", default=None, help="CSV of benign Tanglish messages ('message' column)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    ap.add_argument("--quick", action="store_true", help="1 fold, 1 epoch: a fast end-to-end check")
    ap.add_argument("--restart", action="store_true", help="ignore saved progress and start from the beginning")
    args = ap.parse_args()
    if args.quick:
        args.folds, args.epochs = 1, 1
    args.folds = max(1, min(5, args.folds))
    exps = {int(x) for x in args.experiments.split(",")}

    if not AUDIT_CSV.exists():
        raise SystemExit("results/audit_rows.csv not found. Run: python3 src/audit.py")
    if exps & {4, 5, 6} and not (RESULTS / "tanglish_ham_alignment.csv").exists():
        raise SystemExit("results/tanglish_ham_alignment.csv not found. Run: python3 src/align_translations.py")
    device = pick_device(args.device)
    print(f"Model {args.model} on {device}", flush=True)
    ud, t, c, probes, benign = load_data(args.benign_csv)
    clf = Classifier(args, device)
    RESULTS.mkdir(exist_ok=True)
    signature = dict(model=args.model, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                     max_len=args.max_len, seed=args.seed, benign_csv=args.benign_csv)
    prog = Progress(RESULTS / ("muril_progress_quick.json" if args.quick else "muril_progress.json"),
                    signature, restart=args.restart)

    R = {"config": dict(model=args.model, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                        max_len=args.max_len, seed=args.seed, device=str(device), quick=args.quick,
                        benign_csv=args.benign_csv, torch=torch.__version__)}
    t0 = time.time()
    if 1 in exps:
        R["exp1"] = experiment1(args, clf, ud, c, prog)
    if 2 in exps:
        R["exp2"] = experiment2(args, clf, ud, t, probes, benign, prog)
    if 3 in exps:
        R["exp3"] = experiment3(args, clf, ud, t, c, probes, benign, prog)
    if exps & {4, 5, 6}:
        R["exp456"] = experiments456(args, clf, prog, exps)
    R["runtime_minutes"] = round((time.time() - t0) / 60, 1)

    RESULTS.mkdir(exist_ok=True)
    suffix = "_quick" if args.quick else ""
    (RESULTS / f"muril_results{suffix}.json").write_text(json.dumps(R, indent=1, default=str))
    write_tables(R)
    if suffix:
        (RESULTS / "muril_tables.md").rename(RESULTS / "muril_tables_quick.md")
    print(f"\nDone in {R['runtime_minutes']} min.\n")
    print((RESULTS / f"muril_tables{suffix}.md").read_text())


if __name__ == "__main__":
    main()
