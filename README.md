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

- Running time with the saved model results (default): about 10 minutes (MacBook Air, Apple M3, 16 GB of memory).
- Fitting all models again (`RERUN_MODELS = True` in `03_model.ipynb`): about 3 hours (measured on a MacBook Air, Apple M3, 16 GB).
- Resources beyond the provided workspace: `02_clean.ipynb` and `03_model.ipynb`, as committed, need more than the 4 GB of memory of the Nuvolos workspace. They were run on the MacBook Air above (Python 3.13.5), which produced the saved results. `01_get_data.ipynb` and `04_figures.ipynb` run in the workspace.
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

Tables 5 and 6 (Appendix) only describe the variables and contain no results; they are written directly in the paper.

## Where the data came from

Horse racing results, 2010–2020 (`horses_<year>.csv` and `races_<year>.csv`), from the Kaggle dataset
[hwaitt/horse-racing](https://www.kaggle.com/datasets/hwaitt/horse-racing). Licence and download details: [`data/README.md`](data/README.md).

## Recording

The presentation is available [here](https://1drv.ms/v/c/b3467eda1f34304a/IQDFlzJG4WbGRKI57u0Sn49kASDq774UKxVmQ28tGYe7b54?e=BzMzeB).
## Declaration of tools and reused code

The full declaration is in Appendix C of the paper.

- **Claude Code:** initial repository scaffold (folder layout, `helpers.py`, notebook templates and README template), download code in `01_get_data.ipynb`, the function `load_raw`, model code and helper functions; support with the design of the analysis and project notes.
- **Claude (chat):** help with the cleaning code and the analysis plan, help drafting the data section, review of the repository setup.
- **Claude (writing assistant):** drafting, correction and review of the paper with the author; literature search and source checks; table and figure code in `04_figures.ipynb`; LaTeX preparation; checks of code and reported numbers; help with the README.
- **Claude (presentation):** slide deck and draft speaker notes for the recording.