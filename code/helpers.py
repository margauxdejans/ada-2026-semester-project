"""Shared helpers imported by every notebook (Requirement 4.9).

Anything used in more than one notebook belongs here rather than being
copied between notebooks.
"""

from pathlib import Path
import random

import numpy as np

from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

from scipy import sparse, stats

import pandas as pd

# --- Paths -----------------------------------------------------------------
# Relative to the repository, never absolute, so the code runs on any machine.
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"

# --- Data -----------------------------------------------------------------
# Years of the Kaggle dataset hwaitt/horse-racing used in the project.
YEARS = list(range(2010, 2021))  # 2010–2020 inclusive


def load_raw(kind: str, years=None):
    """Load and stack the raw yearly files for `kind` ("horses" or "races").

    Reads data/raw/<kind>_<year>.csv for each year (written by 01_get_data.ipynb)
    and returns one DataFrame with a `file_year` column saying which file each row came from.
    """
    import pandas as pd

    if kind not in ("horses", "races"):
        raise ValueError(f"kind must be 'horses' or 'races', not {kind!r}")
    frames = []
    for year in years or YEARS:
        path = DATA_RAW / f"{kind}_{year}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run code/01_get_data.ipynb first")
        frames.append(pd.read_csv(path, low_memory=False).assign(file_year=year))
    return pd.concat(frames, ignore_index=True)


# --- Reproducibility -------------------------------------------------------
SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Fix the random seeds so every run gives the same numbers."""
    random.seed(seed)
    np.random.seed(seed)


def ensure_dirs() -> None:
    """Create the output folders if they do not exist yet."""
    for d in (DATA_RAW, DATA_PROCESSED, FIGURES):
        d.mkdir(parents=True, exist_ok=True)


def save_figure(fig, name: str) -> Path:
    """Save a matplotlib figure to figures/<name>.pdf and .png for the paper."""
    ensure_dirs()
    pdf_path = FIGURES / f"{name}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight")
    return pdf_path


def save_table(df, name: str) -> Path:
    """Save a pandas DataFrame as a LaTeX table in figures/<name>.tex."""
    ensure_dirs()
    path = FIGURES / f"{name}.tex"
    df.to_latex(path, index=True, float_format="%.3f")
    return path


# --- Evaluation ------------------------------------------------------------

def evaluate(y_true, p, eps=1e-15):
    """ROC-AUC, PR-AUC and log-loss, per runner."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return {"roc_auc": roc_auc_score(y_true, p),
            "pr_auc": average_precision_score(y_true, p),
            "log_loss": log_loss(y_true, p)}


def n_places(runners):
    """Number of paying places by field size (1 up to 4 runners, 2 for 5-7, 3 for 8-15, 4 for 16+)."""
    return np.select([runners <= 4, runners <= 7, runners <= 15], [1, 2, 3], default=4)


def row_log_loss(y, p, eps=1e-15):
    """Log-loss of each row."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    y = np.asarray(y)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def race_bootstrap(loss_a, loss_b, race_ids, n_boot=1000, seed=42):
    """Mean of loss_a - loss_b with a 95% bootstrap interval, resampling whole races."""
    codes, _ = pd.factorize(race_ids)
    diff = np.asarray(loss_a) - np.asarray(loss_b)
    sums, counts = np.bincount(codes, weights=diff), np.bincount(codes)
    rng = np.random.default_rng(seed)
    est = np.empty(n_boot)
    for b in range(n_boot):
        s = rng.integers(0, len(sums), len(sums))
        est[b] = sums[s].sum() / counts[s].sum()
    return diff.mean(), np.percentile(est, [2.5, 97.5])


def dm_test(loss_a, loss_b, race_ids):
    """Diebold-Mariano test of equal mean loss, variance clustered by race (ratio estimator).
    Returns the mean difference loss_a - loss_b, the z statistic and the two-sided p-value."""
    codes, _ = pd.factorize(race_ids)
    diff = np.asarray(loss_a) - np.asarray(loss_b)
    sums, counts = np.bincount(codes, weights=diff), np.bincount(codes)
    n_races = len(sums)
    mean_diff = sums.sum() / counts.sum()
    resid = sums - mean_diff * counts
    se = np.sqrt(n_races / (n_races - 1) * (resid ** 2).sum()) / counts.sum()
    z = mean_diff / se
    return mean_diff, z, 2 * stats.norm.sf(abs(z))


# --- Features --------------------------------------------------------------

def add_market_probability(df, eps=1e-6):
    """Adds p_market = decimalPrice / margin and its logit (odds-only feature)."""
    df = df.copy()
    df["p_market"] = df["decimalPrice"] / df["margin"]
    p = df["p_market"].clip(eps, 1 - eps)
    df["logit_p_market"] = np.log(p / (1 - p))
    return df

def add_missing_flags(df, cols=("OR", "class", "saddle", "gfather")):
    """1 if the value is missing (used by the logistic regression; trees use NaN natively)."""
    df = df.copy()
    for c in cols:
        df[f"{c}_missing"] = df[c].isna().astype(int)
    return df


def add_relative_features(df, cols=("OR", "weight")):
    """Value minus the race mean (known before the race, nothing to fit)."""
    df = df.copy()
    race = df.groupby("rid")
    for c in cols:
        df[f"{c}_rel"] = df[c] - race[c].transform("mean")
    return df


def fit_prize_medians(train):
    """Median prize per country and overall, from the training years only."""
    return train.groupby("country")["prize"].median(), train["prize"].median()


def add_log_prize(df, country_median, overall_median):
    """log(prize) minus log(country median prize); unseen countries use the overall median."""
    df = df.copy()
    med = df["country"].map(country_median).fillna(overall_median)
    df["log_prize_rel"] = np.log(df["prize"]) - np.log(med)
    return df

def add_headgear_flags(df):
    """0/1 flags per item: b blinkers, h hood, p cheekpieces, t tongue tie, v visor, eye (e, e/s, e/c); 'none' gives zeros."""
    df = df.copy()
    code = df["headgear_code"].fillna("none")
    has_gear = code != "none"
    for letter in "bhptv":
        df[f"hg_{letter}"] = (has_gear & code.str.contains(letter, regex=False)).astype(int)
    df["hg_eye"] = (has_gear & code.str.contains("e", regex=False)).astype(int)
    return df

TE_COLS = ["trainerName", "jockeyName", "father", "mother", "gfather"]
TE_TARGETS = {"win": "res_win", "place": "res_place"}

def target_encode(df, col, target, k, train_mask):
    """Smoothed target rate per name, from the training rows only.
    Training rows: the same horse's own rows are left out (leave-horse-out).
    Other rows: the full training statistics. Unseen or missing names get the training rate."""
    prior = df.loc[train_mask, target].mean()
    tr = df.loc[train_mask, [col, "horseName", target]]
    by_name = tr.groupby(col)[target]
    stats = by_name.agg(["sum", "count"])
    enc = df[col].map((stats["sum"] + k * prior) / (stats["count"] + k))
    by_name_horse = tr.groupby([col, "horseName"])[target]
    wins = by_name.transform("sum") - by_name_horse.transform("sum")
    n = by_name.transform("count") - by_name_horse.transform("count")
    enc.loc[tr.index] = (wins + k * prior) / (n + k)
    return enc.fillna(prior)


def add_target_encodings(df, k, train_mask, cols=TE_COLS, targets=TE_TARGETS):
    """Adds te_<name>_win and te_<name>_place for each name column."""
    df = df.copy()
    for col in cols:
        for short, target in targets.items():
            df[f"te_{col}_{short}"] = target_encode(df, col, target, k, train_mask)
    return df


BIN_COLS = ["age", "weight", "saddle", "runners", "OR", "OR_rel", "weight_rel", "log_prize_rel"]
CAT_COLS = ["country", "going", "race_type", "class", "month", "metric"]
FLAG_COLS = ["is_jump", "arabian_race", "hg_b", "hg_h", "hg_p", "hg_t", "hg_v", "hg_eye"]
TE_FEATURES = [f"te_{c}_{t}" for c in TE_COLS for t in ("win", "place")]

def _as_str(s):
    return s.astype("object").where(s.notna(), "missing").astype(str)


def _onehot(codes, n_levels):
    rows = np.flatnonzero(codes >= 0)   # code -1 = unseen level -> all zeros
    return sparse.csr_matrix((np.ones(len(rows)), (rows, codes[rows])),
                             shape=(len(codes), n_levels))


def fit_design(train, bins=10, course_min=1000, bin_cols=BIN_COLS):
    """Everything learned for the logistic design matrix, from the training rows only."""
    spec = {"bin_cols": list(bin_cols), "bins": {}, "levels": {}}
    for c in bin_cols:
        qs = np.linspace(0, 1, bins + 1)[1:-1]
        spec["bins"][c] = np.unique(np.quantile(train[c].dropna(), qs))
    for c in CAT_COLS:
        spec["levels"][c] = sorted(_as_str(train[c]).unique())
    counts = _as_str(train["course"]).value_counts()
    spec["levels"]["course"] = sorted(counts[counts >= course_min].index) + ["other"]
    spec["te_mean"], spec["te_std"] = train[TE_FEATURES].mean(), train[TE_FEATURES].std()
    spec["odds_mean"], spec["odds_std"] = train["logit_p_market"].mean(), train["logit_p_market"].std()
    return spec


def transform_design(df, spec, odds=False):
    """Sparse design matrix: binned numerics (missing = own bin), one-hot categoricals,
    0/1 flags and standardised target encodings. Unseen levels give all zeros."""
    blocks, names = [], []
    for c in spec["bin_cols"]:
        edges = spec["bins"][c]
        x = df[c].to_numpy(dtype=float)
        codes = np.digitize(x, edges)
        codes[np.isnan(x)] = len(edges) + 1
        blocks.append(_onehot(codes, len(edges) + 2))
        names += [f"{c}_bin{i}" for i in range(len(edges) + 1)] + [f"{c}_missing"]
    for c in CAT_COLS:
        levels = spec["levels"][c]
        codes = pd.Categorical(_as_str(df[c]), categories=levels).codes
        blocks.append(_onehot(codes, len(levels)))
        names += [f"{c}={lvl}" for lvl in levels]
    levels = spec["levels"]["course"]
    course = _as_str(df["course"])
    course = course.where(course.isin(levels[:-1]), "other")
    blocks.append(_onehot(pd.Categorical(course, categories=levels).codes, len(levels)))
    names += [f"course={lvl}" for lvl in levels]
    te = ((df[TE_FEATURES] - spec["te_mean"]) / spec["te_std"]).to_numpy()
    dense = np.hstack([df[FLAG_COLS].to_numpy(dtype=float), te])
    blocks.append(sparse.csr_matrix(dense))
    names += FLAG_COLS + TE_FEATURES
    if odds:
        z = ((df["logit_p_market"] - spec["odds_mean"]) / spec["odds_std"]).to_numpy()[:, None]
        blocks.append(sparse.csr_matrix(z))
        names.append("logit_p_market")
    return sparse.hstack(blocks, format="csr"), names

def point_in_time_encode(df, col, target, k, prior):
    """Smoothed rate of each name over its strictly earlier race dates (same-day races excluded).
    Uses only results before each row's own date, so no future information."""
    daily = df.groupby([col, "date"])[target].agg(["sum", "count"])
    before = daily.groupby(level=0).cumsum() - daily
    before = before.reset_index().rename(columns={"sum": "s", "count": "n"})
    m = df[[col, "date"]].merge(before, on=[col, "date"], how="left")
    enc = (m["s"].to_numpy() + k * prior) / (m["n"].to_numpy() + k)
    return pd.Series(enc, index=df.index).fillna(prior)   # no history or missing name: prior


def add_point_in_time_encodings(df, k, train_mask, cols=TE_COLS, targets=TE_TARGETS):
    """Same columns as add_target_encodings, but point-in-time. Prior = overall training rate."""
    df = df.copy()
    for col in cols:
        for short, target in targets.items():
            prior = df.loc[train_mask, target].mean()
            df[f"te_{col}_{short}"] = point_in_time_encode(df, col, target, k, prior)
    return df

# --- Tree features ---

TREE_NUM = list(BIN_COLS)   # all eight numeric features were kept (no collinearity above 0.9)


def fit_tree_spec(train, course_min=500):
    """Levels of the categorical features, from the training rows only (missing is its own level)."""
    levels = {c: sorted(_as_str(train[c]).unique()) for c in CAT_COLS}
    counts = _as_str(train["course"]).value_counts()
    levels["course"] = sorted(counts[counts >= course_min].index) + ["other"]
    return {"levels": levels}


def transform_tree(df, spec, odds=False):
    """Float32 matrix for the tree models: NaN kept, categoricals as integer codes.
    Unseen levels become NaN; unseen courses go to 'other'. odds=True adds p_market (set C)."""
    cols = {c: df[c].to_numpy(dtype=float) for c in TREE_NUM}
    for c in CAT_COLS:
        codes = pd.Categorical(_as_str(df[c]), categories=spec["levels"][c]).codes.astype(float)
        codes[codes < 0] = np.nan
        cols[c] = codes
    levels = spec["levels"]["course"]
    course = _as_str(df["course"])
    course = course.where(course.isin(levels[:-1]), "other")
    cols["course"] = pd.Categorical(course, categories=levels).codes.astype(float)
    for c in FLAG_COLS + TE_FEATURES:
        cols[c] = df[c].to_numpy(dtype=float)
    if odds:
        cols["p_market"] = df["p_market"].to_numpy(dtype=float)
    return pd.DataFrame(cols, index=df.index).astype(np.float32)