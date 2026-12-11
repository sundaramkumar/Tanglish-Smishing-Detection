# MuRIL Transformer Baseline

`src/muril_experiments.py` repeats Experiments 1 to 6 of the paper with a fine-tuned transformer, [MuRIL](https://huggingface.co/google/muril-base-cased) (`google/muril-base-cased`). It is a separate script: `audit.py`, `experiments.py`, `run_all.sh` and their results are not changed.

MuRIL was chosen because Google pre-trained it on 17 Indian languages including transliterated text, so it has seen Tamil written in Roman letters (Tanglish). mBERT has not.

## Setup (once)

```bash
cd tanglish-smishing-code
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-muril.txt
```

The first run downloads the model from Hugging Face (about 950 MB).

## Run

```bash
bash run_muril.sh --quick     # fast check, a few minutes: 1 CV fold, 1 epoch
bash run_muril.sh             # full run used for the paper
```

Run `--quick` first to confirm everything works, then the full run. The full run fine-tunes the model 17 times: 5 cross-validation folds (Experiment 1), 1 for Experiment 2, 3 for Experiment 3, and 8 for Experiments 4 to 6 on benign Tanglish (block 1 of 5; the word SVM is rerun on the same block for a like-for-like comparison). On an Apple MacBook Air (M5) the 17 runs took 20 to 137 minutes each, about 14 hours in total; the runs with benign Tanglish in training are the longest. On an Intel Mac without a GPU it would take several days. Progress is printed as it goes, and you can run parts separately: `--experiments 4`, `--experiments 5`, `--experiments 6 --groups A` and so on. Finish with the plain command once to assemble all tables (finished runs are skipped).

Useful options (`python3 src/muril_experiments.py --help` lists all):

| Option | Default | Meaning |
|---|---|---|
| `--experiments 2,3` | `1,2,3,4,5,6` | run only some experiments |
| `--folds 2` | `5` | fewer cross-validation folds in Experiment 1 |
| `--epochs` | `3` | training epochs per run |
| `--batch-size` | `16` | lower to 8 if the Mac runs out of memory |
| `--blocks 1,2` | `1` | benign blocks (1 to 5) used in Experiments 4 to 6 |
| `--groups A` | `A,B,D` | scam groups held out in Experiment 6; run one group per session |
| `--benign-csv FILE` | none | other benign Tanglish messages that are NOT translations of UCI (CSV with a `message` column) |
| `--device` | `auto` | `mps` (Apple GPU), `cuda`, or `cpu` |

The script refuses a benign file that contains UCI training messages, since those would leak into training.

## If the run is interrupted

Results are saved after every training run in `results/muril_progress.json`. After a power cut or Ctrl+C, run the same command again: finished runs are skipped ("already done, skipping") and it continues from the next one. You can also stop on purpose and continue another day. Use `--restart` to throw away saved progress. Keep the Mac on power and awake with `caffeinate -i`:

```bash
caffeinate -i bash run_muril.sh 2>&1 | tee -a results/muril_log.txt
```

## Output

- `results/muril_tables.md`: MuRIL results in the paper's table layout, with the TF-IDF word SVM alongside for comparison
- `results/muril_results.json`: every number, plus the settings used
- `--quick` runs write `muril_tables_quick.md` and `muril_results_quick.json` instead, so a check never overwrites a full run

## Reproducibility

Seeds are fixed (42), but GPU training is not bit-for-bit deterministic, especially on Apple `mps`. Repeated runs can differ by a point or so. Report the settings printed at the top of `muril_tables.md` with the results.
