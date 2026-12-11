# Tanglish Smishing Detection: Data and Code

Data and code for the paper "Tanglish Smishing: A Tamil–English Code-Mixed Scam SMS Corpus and What It Takes to Detect Local Scams Without Flagging Ordinary Tanglish" by Kumar Sundaram and Akash Kumar.

Tanglish is Tamil typed in Roman letters and mixed with English. The repository holds 754 Tanglish scam messages, 4,827 benign Tanglish messages, and the scripts that produce every number, table and figure in the paper.

There are three parts, and each one can be run on its own:

| Part | Script | Time | Paper |
|---|---|---|---|
| Audit and Experiments 1–3 | `run_all.sh` | about a minute | Sections 3.1–3.2, 5.1–5.3; Tables 1, 3–5; Figure 1 |
| Benign Tanglish, Experiments 4–6 | `run_benign.sh` | about 8 minutes | Sections 3.3, 5.3–5.4; Tables 6–7; Figure 2 |
| MuRIL transformer baseline | `run_muril.sh` | about 14 hours on an M5 MacBook Air | Section 5.5; Table 8 |

All results are already in `results/`, so you only need to run something to check it.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python3 -m pip install -r requirements.txt
bash run_all.sh
bash run_benign.sh
```

MuRIL needs PyTorch and a 950 MB model download. Setup and options are in [MURIL.md](MURIL.md).

## What each script does

| Step | Command | Produces |
|---|---|---|
| 1 | `python3 src/audit.py` | `results/audit_rows.csv`, `audit_benign_candidates.csv`, `audit_summary.json` (Table 1, Section 3.2) |
| 2 | `python3 src/experiments.py` | `results/results.json`, `results/tables.md` (Tables 3–5 and Experiment 3) |
| 3 | `python3 src/make_figure.py` | `results/figure1_recall_by_group.png` (Figure 1) |
| 4 | `python3 src/align_translations.py` | `results/tanglish_ham_alignment.csv`, `alignment_summary.json`: the UCI message each benign translation comes from |
| 5 | `python3 src/benign_experiments.py` | `results/benign_results.json`, `results/benign_tables.md` (Tables 6–7) |
| 6 | `python3 src/make_figure2.py` | `results/figure2_benign_fpr.png` (Figure 2) |
| 7 | `python3 src/muril_experiments.py` | `results/muril_results.json`, `results/muril_tables.md`, `muril_log.txt`, `muril_progress.json` (Table 8 and the MuRIL rows of Tables 3–4) |

Later steps read the output of earlier ones, so run them in order. `results/tables.md` also prints the Experiment 3 recall figures that Section 5.3 reports in the text, plus some extra detail that is not in the paper (top spam-weighted features and the scores of the four benign probes).

## Folder layout

```
data/
  tanglish_phishing_scam_dataset.csv         754 Tanglish scam messages
  tanglish_phishing_scam_dataset_README.txt  schema, provenance and sources
  tanglish_ham_translations.csv              4,827 benign Tanglish messages
  audit_decisions.csv                        hand decisions taken after the audit
  SMSSpamCollection                          UCI SMS Spam Collection (training data)
src/
  common.py               paths, loaders, provenance groups, the five TF-IDF classifiers
  audit.py                provenance groups, UCI linking, duplicates, benign-origin check
  experiments.py          Experiments 1-3
  make_figure.py          Figure 1
  align_translations.py   links each benign translation to its UCI original
  benign_experiments.py   Experiments 4-6
  make_figure2.py         Figure 2
  muril_experiments.py    MuRIL on Experiments 1-6
results/                  outputs of the scripts
```

## The scam messages

`tanglish_phishing_scam_dataset.csv` has six columns: `id, message, label, scam_category, red_flags, provenance`. All 754 rows are labelled as scams. None is an intercepted SMS received by an identified person. The messages were collected from public web pages and GitHub repositories, or translated from the UCI corpus, and the authors rendered them in Tanglish by hand. The corpus therefore tests whether a classifier recognises Tanglish versions of known scam patterns. It does not measure how often those patterns occur in real inboxes.

The rows fall into four groups by id range (`group_of` in `src/common.py`):

| Group | Ids | Source | Rows |
|---|---|---|---|
| A. Seed | TX001–TX035 | Collected from public web pages and repositories and rendered in Tanglish. 31 of the 35 are labelled in the `provenance` field as synthetic examples or adaptations of documented patterns; four have no label. | 35 |
| B. Call scripts | TX036–089, TX274–297, TX655–665 | Tanglish renderings of scripts from the ScamShield-AI repository, whose own data is synthetic | 89 |
| C. UCI translations | all other ids up to TX654 | Tanglish translations of UCI SMS Spam Collection spam | 541 |
| D. Templates | TX666–TX754 | Template-style messages collected from public web pages and GitHub repositories and rendered in Tanglish. All 89 are labelled in the `provenance` field as synthetic examples for detection training. Links use reserved example domains. | 89 |

In group A, phone numbers, links and attachments are replaced by placeholders such as `[suspicious link]`. The sources behind groups A and D are listed in `data/tanglish_phishing_scam_dataset_README.txt`. The dataset does not record which source each message came from.

The audit finds 54 exact duplicates and four translations of UCI messages that are benign in the original but carried a scam label (TX100, TX118, TX119, TX136). Both are removed from the scam set, which leaves 696 messages. The four are kept as benign probes. `data/audit_decisions.csv` records each decision and its reason. To change a decision, edit that file and rerun the scripts.

## The benign Tanglish messages

`data/tanglish_ham_translations.csv` (columns `id, message, label, provenance`; ids TX755–TX5581) holds Tanglish translations of the UCI ham messages, in the order of the UCI file. They were produced with Claude for Excel (Anthropic) and then corrected by both authors, who also split some long messages into two rows. 4,734 remain after removing exact duplicates.

They are translations of everyday chat from the late 2000s (mainly the UK and Singapore), not Tanglish typed on Indian phones, and they contain no Indian bank, OTP or delivery messages. Treat the false-positive rates measured on them as optimistic.

Because the models train on UCI, each translation must be tested by a model that never saw its English original. `align_translations.py` finds each original (96.9% agreement with confident text matches). `benign_experiments.py` then cuts UCI ham into five contiguous blocks. For each block, it removes the block's UCI messages and every translation of the same sentences from training, and it skips translations within 20 rows of a block edge. 4,539 translations are tested in total. The script docstrings give the details.

- Experiment 4: false-positive rate on English and Tanglish ham, trained on UCI only
- Experiment 5: the same after adding all Tanglish scams to training
- Experiment 6: one scam group held out, trained with and without benign Tanglish

## MuRIL

`src/muril_experiments.py` fine-tunes `google/muril-base-cased` on the same training sets: 3 epochs, learning rate 2e-5, batch 16, maximum length 128, seed 42. It runs on benign block 1 only for Experiments 4–6, and the word SVM is rerun on that block for comparison. The script saves progress after every run, so an interrupted run can be resumed. See [MURIL.md](MURIL.md).

## The UCI SMS Spam Collection

`data/SMSSpamCollection` is the unmodified UCI file (5,574 messages, 747 spam). It is included here so the results can be reproduced without a download, and it is redistributed under CC BY 4.0. Cite:

T.A. Almeida, J.M. Gómez Hidalgo, A. Yamakami, Contributions to the Study of SMS Spam Filtering: New Collection and Results, Proceedings of the 11th ACM Symposium on Document Engineering, 2011, 259-262. https://doi.org/10.1145/2034691.2034742

Source: https://archive.ics.uci.edu/dataset/228/sms+spam+collection

## Reproducibility notes

- The TF-IDF results were produced with Python 3.13, pandas 3.0.5, numpy 2.5.3, scikit-learn 1.9.1 and matplotlib 3.11.2. Other versions should give the same numbers for MNB, LR and the SVMs. Random forest figures may move by a fraction of a point.
- Seeds are fixed: `StratifiedKFold(random_state=42)`, `RandomForestClassifier(random_state=0)`, and seed 42 for MuRIL. The linear models and naive Bayes are deterministic.
- MuRIL was run with PyTorch 2.14.1 on Apple MPS. GPU training is not bit-for-bit deterministic, so a rerun can differ by a point or so.
- `results/*tables.md` print each table in the paper's layout, so the two can be compared line by line.

## Use of generative AI

The benign translations were produced with Claude for Excel and corrected by both authors. Claude (Anthropic) helped write the analysis code and check the reported numbers against the result files. The authors did not use generative AI to write the scam messages in groups A, B and D. They rendered those messages into Tanglish by hand.

## Safety

Do not replace placeholders with live malicious links, and do not use the corpus to contact real people. In India, report financial cyber fraud by calling 1930 or at https://cybercrime.gov.in/.

## Licence

Data: CC BY 4.0
Code: MIT
