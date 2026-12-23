# Predicting horse race outcomes: pre-race characteristics against bookmaker odds

End-of-semester project (Autumn 2026) for the Advanced Data Analytics course at HEC Lausanne.

**Author:** Margaux de Jans

## What the project does

The project predicts whether a horse wins, or places, a race from information known before the race (age, weight carried, trainer, jockey, pedigree, official rating, race type and conditions) and compares this with the bookmakers' odds as a benchmark. It uses about 1.8 million runner records from 180,778 races (2010-2020, Kaggle) and compares logistic regression, random forest and gradient boosting, trained on earlier years and tested on later years, with ROC-AUC, PR-AUC and log-loss, and SHAP for interpretation.

## What the repository holds

```
paper.pdf              the research paper (SIAM style, ~10 pages)
README.md              this file: how to reproduce, in order
requirements.txt       the packages needed
recording.mp4          ~15-minute presentation, or a link below if too large
code/
  01_get_data.ipynb    stage 1: download the raw data  -> data/raw/
  02_clean.ipynb       stage 2: clean it               -> data/processed/
  03_model.ipynb       stage 3: fit the models         -> data/processed/
  04_figures.ipynb     stage 4: figures and tables     -> figures/
  helpers.py           code used in more than one notebook
data/                  the data, or the instructions that fetch it (see data/README.md)
figures/               every figure and table that appears in the paper
```

## What to install

```bash
pip install -r requirements.txt
```
The results were produced with Python 3.13.5.

## What to run, in order

Run each notebook from top to bottom in a freshly started kernel:

1. `code/01_get_data.ipynb`
2. `code/02_clean.ipynb`
3. `code/03_model.ipynb`
4. `code/04_figures.ipynb`

Or run all of them from the command line:

```bash
for nb in code/0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$nb"; done
```

## Running time and resources

- Running time with the saved model results (default): TO FILL IN minutes.
- Fitting all models again (`RERUN_MODELS = True` in `03_model.ipynb`): several hours (measured on a MacBook Air).
- Resources beyond the provided workspace: TO FILL IN (none, or what each result was run on).
- API keys: a free Kaggle API token, only if the data is not already in `data/raw/`. Set it as the environment variable
  `KAGGLE_API_TOKEN` or save it to `~/.kaggle/access_token` — never inside this repository.

## What it produces

- `data/processed/horses_clean.csv.gz` (`02_clean.ipynb`): the cleaned data, one row per horse per race (1,784,425 rows, 31 columns). Not committed to git; regenerate it by running `02_clean.ipynb`.
- `data/processed/cleaning_log.csv` (`02_clean.ipynb`): every cleaning step with the number of rows or races it affected; the counts quoted in the data section of the paper.
- `data/processed/*.csv` and saved test predictions (`03_model.ipynb`): model results.
- `figures/` (`04_figures.ipynb`):

| In the paper | File in `figures/` |
|---|---|
| Table 1 | `tab_data_split.tex` |
| Table 2 | `tab_test_metrics.tex` |
| Table 3 | `tab_main_comparisons.tex` |
| Table 4 | `tab_sensitivity.tex` |
| Table 7 (Appendix B) | `tab_subgroups.tex` |
| Figure 1 | `fig_calibration.pdf` |
| Figure 2 | `fig_reduction_by_year.pdf` |
| Figure 3 | `fig_shap_groups.pdf` |

## Where the data came from

Horse racing results, 2010–2020 (`horses_<year>.csv` and `races_<year>.csv`), from the Kaggle dataset
[hwaitt/horse-racing](https://www.kaggle.com/datasets/hwaitt/horse-racing). Licence and download details: [`data/README.md`](data/README.md).

## Recording

TO FILL IN: `recording.mp4` in this repository, or a working link.

## Declaration of tools and reused code

See the appendix of the paper. The initial repository scaffold (folder layout, `helpers.py`,
notebook templates and this README template) was generated with Claude Code.