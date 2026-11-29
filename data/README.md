# Data

- `raw/` — the data exactly as downloaded by `code/01_get_data.ipynb`. Never edited by hand.
- `processed/` — the cleaned data and model outputs written by `code/02_clean.ipynb` and `code/03_model.ipynb`.

## Source

| Data set | Source (URL) | Downloaded on | Licence | Included in repo? |
|----------|--------------|---------------|---------|-------------------|
| Horse racing — `horses_<year>.csv`, `races_<year>.csv`, 2010–2020 (22 files) | Kaggle, [hwaitt/horse-racing](https://www.kaggle.com/datasets/hwaitt/horse-racing) (uploader: hwaitt; scraped from public websites) | 21 Nov 2026 | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): non-commercial use only | No: not redistributed in this repository (scraped data, Requirement 4.15). Fetched by `01_get_data.ipynb` |


Data: "Horse Racing" by hwaitt, Kaggle, licensed CC BY-NC 4.0. The licence allows sharing and adapting the data with attribution, for non-commercial purposes only; it is used here for academic work only.
The raw files are not included in this repository; `code/01_get_data.ipynb` downloads them.
The licence record saved by Kaggle's API is in `raw/dataset-metadata.json`.

### How to obtain the data

Either run `code/01_get_data.ipynb` with a Kaggle API token (instructions at the top of the notebook), or download
the 22 files by hand from the dataset page (*Download*, sign-in required) and put them in `data/raw/` unchanged.
The notebook then lists their sizes and row counts.

## Cleaning log

Produced by `code/02_clean.ipynb`. The full step-by-step log (with row and race counts) is saved to `data/processed/cleaning_log.csv`; the raw files in `data/raw/` are never modified.

**Start:** 1,786,641 runner rows in 181,788 races. **End:** 1,784,425 rows in 180,778 races (`data/processed/horses_clean.csv.gz`, 31 columns).

| Step | Affected | What was done |
|---|---|---|
| Races with no runner rows | 778 races | dropped |
| Race with no recorded winner | 1 race (16 rows) | dropped |
| Bookmaker margin above 2 | 231 races (2,200 rows) | dropped (prices not credible) |
| Arabian-breed races | 814 races | flagged `arabian_race`; real country recovered from the course for the 808 coded `ARAB` |
| Class 0 (not given) | 73,741 races | set to missing |
| Going of abandoned races | 9 races | set to missing |
| Going missing in the source | 19 races | labelled `Unknown` |
| Prize of 1 | 1 race | set to missing |
| Age outside 2-20 | 35 rows | set to missing |
| Weight of 0 or above 90 kg | 3 rows | set to missing |
| Saddle-cloth number 0 | 1,261 rows | set to missing |
| Name spellings (case, spaces) | 8 names merged | standardised (trainer 2, jockey 3, mother 3) |
| Blank head gear | 1,201,446 rows | coded `none` |

Kept as missing, to be handled in the modelling stage (training years only): official rating (783,753 rows), saddle-cloth number (66,223 rows) and class.
