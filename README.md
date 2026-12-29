# Phishing or just a verification code?

Code, labels and result tables for the manuscript *Phishing or just a verification code? Company mail missing from training corpora and false alarms in phishing detectors* (Aditya Sinha, Manipal University Jaipur; manuscript in preparation).

**Finding.** Six phishing detectors that flag 0.5% to 6.7% of ordinary legitimate mail flag 42% to 86% of genuine service mail such as verification codes and policy notices. Adding mail from *other* companies to the training data improves the trade-off on companies never seen in training, for linear classifiers and for fine-tuned DistilBERT and RoBERTa.

## Contents
- `code/`: analysis scripts
- `colab/`: fine-tuning test for a GPU (DistilBERT and RoBERTa)
- `results/`: summary tables, figure and mail-type labels
- `data/README.md`: where to get each dataset. No email text is included here.

## Order of the scripts
Run from the repository root.

1. `tpl.py` templates, `pot.py` recent phishing, `nl.py` newsletters, `pol.py` political mail, `mail150.py` company mail
2. `embed.py` training table and sentence embeddings, `build3.py` year-stamped mail
3. `check.py` personal inbox and AI rewrites, `era_clean.py` effect of year (RQ2)
4. `stage4.py` templates and control additions, `stage5.py` company sample
5. `stage6.py` embeddings of company mail, `stage7.py` company-held-out repair (RQ3)
6. `final.py` scores of all six detectors (RQ1), `tables.py` tables and figure
7. `colab/make.py` builds a GPU notebook from `colab/run.py`; its output is `results/colab_results.json` (scores only, no email text). `finetune.py` turns it into `results/finetune.csv` (RQ3, fine-tuned DistilBERT and RoBERTa)

`tables.py` writes LaTeX fragments to `tex/`; create that folder first.

## Labels
`results/labels_claude.csv` holds the final mail-type labels, keyed by `id` in the company-mail database. They were proposed by a language model (Claude Opus 5.6) and reviewed by the author with the proposals visible. `labels_claude_original.csv` holds the proposals before review. The GPU run was made before the review, so `colab/make.py` reads the original labels; `finetune.py` applies the reviewed ones to the saved scores.

## Limits
These are research scripts, not a product. The paths expect the layout in `data/README.md`, and the full pipeline has not been re-run from a fresh clone. Most of the code was written with Claude (Anthropic).

## Licence
Code: MIT. The datasets keep their own licences.
