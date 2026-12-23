# Generated with Claude Code: initial scaffold and helper functions, including load_raw.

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

import time
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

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
    """0/1 flags per item: b blinkers, h hood, p cheekpieces, t tongue tie, v visor, eye (e, e/s, e/c); 'none' gives zeros.
    'unknown' (used in a sensitivity analysis) gives zeros and hg_unknown = 1."""
    df = df.copy()
    code = df["headgear_code"].fillna("none")
    has_gear = ~code.isin(["none", "unknown"])
    for letter in "bhptv":
        df[f"hg_{letter}"] = (has_gear & code.str.contains(letter, regex=False)).astype(int)
    df["hg_eye"] = (has_gear & code.str.contains("e", regex=False)).astype(int)
    df["hg_unknown"] = (code == "unknown").astype(int)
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
    spec["extra_flags"] = ["hg_unknown"] if "hg_unknown" in train and train["hg_unknown"].any() else []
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
    flags = FLAG_COLS + spec["extra_flags"]
    dense = np.hstack([df[flags].to_numpy(dtype=float), te])
    blocks.append(sparse.csr_matrix(dense))
    names += flags + TE_FEATURES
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
    if "hg_unknown" in df:   # unknown head gear: the flags are missing for the trees
        unknown = df["hg_unknown"].to_numpy() == 1
        for c in [f for f in FLAG_COLS if f.startswith("hg_")]:
            cols[c] = np.where(unknown, np.nan, cols[c])
    if odds:
        cols["p_market"] = df["p_market"].to_numpy(dtype=float)
    return pd.DataFrame(cols, index=df.index).astype(np.float32)

# --- Final models: refit and scoring (Steps 8 to 10) -----------------------
# Settings frozen on the validation years (Steps 5-7); never changed after seeing test results.
PIT_K = 5
LOGIT_SETTINGS = {"bins": 20, "course_min": 500, "C": 0.01}
RF_SETTINGS = {"min_samples_leaf": 50, "max_features": 0.5}
RF_TREES = 300
TREE_COURSE_MIN = 500
LGB_SETTINGS = {"num_leaves": 63, "min_child_samples": 1000, "feature_fraction": 0.5}
LGB_CAT = ["country", "going", "race_type", "class", "month", "metric", "course"]
LGB_FIXED = dict(objective="binary", learning_rate=0.05, n_estimators=3000, reg_lambda=1.0,
                 random_state=SEED, deterministic=True, force_row_wise=True,
                 n_jobs=-1, verbose=-1)

SETS = ("A", "B", "C")
TARGETS = {"win": "res_win", "place": "res_place"}
# Primary comparison (fixed 2026-12-21 before test results): C model with the lowest validation log-loss.
PRIMARY = {"win": "logistic_C_win", "place": "lgb_C_place"}
ODDS_BANDS = ([0, 3, 6, 11, 21, np.inf], ["<3", "3-6", "6-11", "11-21", "21+"])   # left edge included
MIN_RACES = 100   # countries with fewer test races are flagged

MODEL_LABELS = {
    ("logistic", "A"): "A: odds only (logistic)",
    ("logistic", "B"): "B: features only (logistic, PIT)",
    ("logistic", "C"): "C: combined (logistic, PIT)",
    ("rf", "A"): "A: odds only (RF)", ("rf", "B"): "B: features only (RF)", ("rf", "C"): "C: combined (RF)",
    ("lgb", "A"): "A: odds only (LightGBM)", ("lgb", "B"): "B: features only (LightGBM)",
    ("lgb", "C"): "C: combined (LightGBM)",
    ("aplus", "A"): "A+: odds and field size (logistic)",   # post hoc benchmark (Step 8e)
}

NEEDED_COLS = ["rid", "date", "year", "runners", "decimalPrice", "margin", "OR", "weight", "age", "saddle",
               "prize", "country", "going", "race_type", "class", "month", "metric", "course", "is_jump",
               "arabian_race", "headgear_code", "trainerName", "jockeyName", "father", "mother", "gfather",
               "res_win", "res_place"]


def model_label(col):
    """Label of a prediction column named <class>_<set>_<win|place>."""
    cls, s, short = col.split("_")
    if cls == "baseline":
        return "base rate" if s == "base" else ("1/runners" if short == "win" else "places/runners")
    return MODEL_LABELS[(cls, s)]


def _model_cols(preds):
    return [c for c in preds.columns if c != "rid"]


def fit_lgb(X_tr, y_tr, X_va, y_va, num_leaves, min_child_samples, feature_fraction, n_estimators=None):
    """Early stopping on validation log-loss (patience 100); if n_estimators is given, fits that many rounds, no early stopping."""
    params = {**LGB_FIXED, "num_leaves": num_leaves, "min_child_samples": min_child_samples,
              "colsample_bytree": feature_fraction}
    cats = [c for c in LGB_CAT if c in X_tr.columns]
    if n_estimators is not None:
        params["n_estimators"] = n_estimators
        return lgb.LGBMClassifier(**params).fit(X_tr, y_tr, categorical_feature=cats)
    return lgb.LGBMClassifier(**params).fit(
        X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="binary_logloss",
        categorical_feature=cats, callbacks=[lgb.early_stopping(100, verbose=False)])


def _prepare_fit_score(df, fit_years, score_years):
    """All features for one fit. Everything learned from the data (prize medians, PIT prior) uses the
    fit years only. Rows up to the last scored year are kept as history for the point-in-time encodings."""
    d = df.loc[df["year"] <= score_years[1], NEEDED_COLS]
    d = add_market_probability(d)
    d = add_relative_features(d)
    d = add_headgear_flags(d)
    fit_mask = d["year"].between(*fit_years)
    d = add_log_prize(d, *fit_prize_medians(d[fit_mask]))
    d = add_point_in_time_encodings(d, k=PIT_K, train_mask=fit_mask)
    return d[fit_mask], d[d["year"].between(*score_years)]


def refit_and_score(df, fit_years, score_years, model_class, lgb_rounds=None):
    """Fits the models of one class ("baseline", "logistic", "rf", "lgb") on fit_years with the frozen
    settings and returns their probabilities on score_years: column `rid` plus one column per model,
    named <class>_<set>_<win|place>. lgb_rounds: {(target, set): rounds}, no early stopping here."""
    if model_class not in ("baseline", "logistic", "rf", "lgb", "aplus"):
        raise ValueError(model_class)
    if model_class == "baseline":
        fit = df[df["year"].between(*fit_years)]
        te = df[df["year"].between(*score_years)]
        out = te[["rid"]].copy()
        for short, target in TARGETS.items():
            out[f"baseline_base_{short}"] = fit[target].mean()
        out["baseline_rule_win"] = 1 / te["runners"]
        out["baseline_rule_place"] = n_places(te["runners"]) / te["runners"]
        return out
    if model_class == "aplus":
        d = add_market_probability(df.loc[df["year"] <= score_years[1],
                                          ["rid", "year", "runners", "decimalPrice", "margin", "res_win", "res_place"]])
        d["n_places"] = n_places(d["runners"])
        d["log_place_share"] = np.log(d["n_places"] / d["runners"])
        cols = ["logit_p_market", "log_place_share", "runners", "n_places"]
        tr, te = d[d["year"].between(*fit_years)], d[d["year"].between(*score_years)]
        out = te[["rid"]].copy()
        for short, target in TARGETS.items():
            model = LogisticRegression(C=np.inf, max_iter=2000, random_state=SEED).fit(tr[cols], tr[target])
            out[f"aplus_A_{short}"] = model.predict_proba(te[cols])[:, 1]
        return out

    tr, te = _prepare_fit_score(df, fit_years, score_years)
    if model_class == "logistic":
        spec = fit_design(tr, bins=LOGIT_SETTINGS["bins"], course_min=LOGIT_SETTINGS["course_min"],
                          bin_cols=BIN_COLS)
        X_tr = {"A": tr[["logit_p_market"]], "B": transform_design(tr, spec)[0],
                "C": transform_design(tr, spec, odds=True)[0]}
        X_te = {"A": te[["logit_p_market"]], "B": transform_design(te, spec)[0],
                "C": transform_design(te, spec, odds=True)[0]}
    else:
        tree_spec = fit_tree_spec(tr, course_min=TREE_COURSE_MIN)
        X_tr = {"A": tr[["p_market"]], "B": transform_tree(tr, tree_spec),
                "C": transform_tree(tr, tree_spec, odds=True)}
        X_te = {"A": te[["p_market"]], "B": transform_tree(te, tree_spec),
                "C": transform_tree(te, tree_spec, odds=True)}

    out = te[["rid"]].copy()
    for s in SETS:
        for short, target in TARGETS.items():
            t0 = time.time()
            if model_class == "logistic":
                C = np.inf if s == "A" else LOGIT_SETTINGS["C"]
                model = LogisticRegression(C=C, max_iter=1000, random_state=SEED).fit(X_tr[s], tr[target])
            elif model_class == "rf":
                model = RandomForestClassifier(n_estimators=RF_TREES, n_jobs=-1, random_state=SEED,
                                               **RF_SETTINGS).fit(X_tr[s], tr[target])
            else:
                model = fit_lgb(X_tr[s], tr[target], None, None, **LGB_SETTINGS,
                                n_estimators=lgb_rounds[(target, s)])
            out[f"{model_class}_{s}_{short}"] = model.predict_proba(X_te[s])[:, 1]
            print(f"{model_class} {s} {short}: {(time.time() - t0) / 60:.1f} min")
            del model
    return out

def cached_predictions(df, tag, fit_years, score_years, classes, rerun, lgb_rounds=None):
    """One csv.gz per model class in data/processed (ignored by git). Fits if rerun or the file is missing."""
    frames = []
    for cls in classes:
        path = DATA_PROCESSED / f"test_pred_{tag}_{cls}.csv.gz"
        if rerun or not path.exists():
            refit_and_score(df, fit_years, score_years, cls, lgb_rounds).to_csv(
                path, index_label="row", float_format="%.7g")
        frames.append(pd.read_csv(path, index_col="row"))
    assert all(f["rid"].equals(frames[0]["rid"]) for f in frames)
    return pd.concat([frames[0]] + [f.drop(columns="rid") for f in frames[1:]], axis=1)

def score_models(data, preds):
    """ROC-AUC, PR-AUC and log-loss of every model column, per runner."""
    rows = []
    for col in _model_cols(preds):
        target = TARGETS[col.split("_")[2]]
        rows.append({"target": target, "model": model_label(col),
                     **evaluate(data[target].to_numpy(), preds[col].to_numpy())})
    return pd.DataFrame(rows)


def significance_table(data, preds, n_boot=1000):
    """C versus the reference: reduction = log-loss(reference) - log-loss(C), positive means C is better.
    Race-level bootstrap interval and Diebold-Mariano test. `primary` marks the pre-registered comparison."""
    rid = data["rid"].to_numpy()
    rows = []
    for short, target in TARGETS.items():
        y = data[target].to_numpy()
        pairs = [(f"{c}_C_{short}", f"logistic_A_{short}") for c in ("logistic", "rf", "lgb")]
        pairs += [(f"{c}_C_{short}", f"{c}_A_{short}") for c in ("rf", "lgb")]
        for new, ref in pairs:
            if new not in preds.columns or ref not in preds.columns:
                continue
            l_ref, l_new = row_log_loss(y, preds[ref]), row_log_loss(y, preds[new])
            diff, (lo, hi) = race_bootstrap(l_ref, l_new, rid, n_boot=n_boot, seed=SEED)
            _, z, p = dm_test(l_ref, l_new, rid)
            rows.append({"target": target, "model": model_label(new), "reference": model_label(ref),
                         "primary": new == PRIMARY[short] and ref == f"logistic_A_{short}", "ll_reference": l_ref.mean(), "ll_model": l_new.mean(),
                         "reduction": diff, "ci_low": lo, "ci_high": hi, "z": z, "p_value": p})
    return pd.DataFrame(rows)


def calibration_table(data, preds, n_bins=10):
    """Equal-frequency bins of the predicted probability: mean prediction and observed rate per bin."""
    rows = []
    for col in _model_cols(preds):
        if col.startswith("baseline_base"):
            continue
        target = TARGETS[col.split("_")[2]]
        p = preds[col].to_numpy()
        b = pd.qcut(pd.Series(p).rank(method="first"), n_bins, labels=False) + 1
        g = (pd.DataFrame({"bin": b, "p": p, "y": data[target].to_numpy()}).groupby("bin")
             .agg(n=("y", "size"), mean_pred=("p", "mean"), obs_rate=("y", "mean")).reset_index())
        g.insert(0, "model", model_label(col))
        g.insert(0, "target", target)
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def subgroup_table(data, preds):
    """Metrics by country, race class and odds band (decimalPrice). n_races = races with at least one runner in
    the group. `small` flags countries with fewer than MIN_RACES test races."""
    band = pd.cut(np.round(1 / data["decimalPrice"], 6), ODDS_BANDS[0], right=False, labels=ODDS_BANDS[1])
    groups = {"country": data["country"].fillna("missing").astype(str).to_numpy(),
              "class": data["class"].map(lambda v: "missing" if pd.isna(v) else str(int(v))).to_numpy(),
              "odds_band": band.astype(str).to_numpy()}
    cols = [c for c in _model_cols(preds) if not c.startswith("baseline_base")]
    rid = data["rid"].to_numpy()
    rows = []
    for gtype, lab in groups.items():
        for g in pd.unique(lab):
            m = lab == g
            n_races = pd.unique(rid[m]).size
            for col in cols:
                target = TARGETS[col.split("_")[2]]
                y = data[target].to_numpy()[m]
                scores = (evaluate(y, preds[col].to_numpy()[m]) if len(np.unique(y)) == 2
                          else {"roc_auc": np.nan, "pr_auc": np.nan, "log_loss": np.nan})
                rows.append({"group_type": gtype, "group": g, "n_rows": int(m.sum()), "n_races": n_races,
                             "small": gtype == "country" and n_races < MIN_RACES,
                             "target": target, "model": model_label(col), **scores})
    return pd.DataFrame(rows)

# --- SHAP (Step 9) ---------------------------------------------------------
SHAP_SAMPLE = 20_000     # test rows, fixed random sample (seed 42)
SHAP_PLOT_ROWS = 5_000   # first rows of the (randomly ordered) sample kept for the plots
SHAP_GROUPS = {
    "odds": ["p_market"],
    "trainer and jockey": [f"te_{c}_{t}" for c in ("trainerName", "jockeyName") for t in ("win", "place")],
    "lineage": [f"te_{c}_{t}" for c in ("father", "mother", "gfather") for t in ("win", "place")],
    "runner and ratings": ["age", "weight", "saddle", "runners", "OR", "OR_rel", "weight_rel"],
    "race context": ["country", "course", "going", "race_type", "class", "month", "metric",
                     "log_prize_rel", "is_jump", "arabian_race"],
    "head gear": ["hg_b", "hg_h", "hg_p", "hg_t", "hg_v", "hg_eye"],
}


def lgb_shap(df, fit_years, score_years, lgb_rounds, preds):
    """Refits LightGBM B and C (win, place) on fit_years with the frozen settings, checks that they reproduce
    the cached predictions `preds`, and computes exact TreeSHAP values (log-odds, LightGBM pred_contrib) on a
    fixed random sample of the scored rows. Returns feature importance, group importance and a plot sample."""
    tr, te = _prepare_fit_score(df, fit_years, score_years)
    assert te.index.equals(preds.index)
    tree_spec = fit_tree_spec(tr, course_min=TREE_COURSE_MIN)
    X_tr = {"B": transform_tree(tr, tree_spec), "C": transform_tree(tr, tree_spec, odds=True)}
    X_te = {"B": transform_tree(te, tree_spec), "C": transform_tree(te, tree_spec, odds=True)}
    sample = te.sample(n=SHAP_SAMPLE, random_state=SEED).index
    group_of = {f: g for g, fs in SHAP_GROUPS.items() for f in fs}
    imp_rows, grp_rows, plot_parts = [], [], []
    for s in ("B", "C"):
        assert set(X_te[s].columns) <= set(group_of), "feature missing from SHAP_GROUPS"
        for short, target in TARGETS.items():
            t0 = time.time()
            model = fit_lgb(X_tr[s], tr[target], None, None, **LGB_SETTINGS,
                            n_estimators=lgb_rounds[(target, s)])
            assert np.allclose(model.predict_proba(X_te[s])[:, 1], preds[f"lgb_{s}_{short}"].to_numpy(),
                               rtol=1e-5, atol=1e-7), "refit differs from the cached predictions"
            Xs = X_te[s].loc[sample]
            contrib = model.predict(Xs, pred_contrib=True)          # last column = base value
            assert np.allclose(contrib.sum(axis=1), model.predict(Xs, raw_score=True), atol=1e-6)
            sv = pd.DataFrame(contrib[:, :-1], columns=Xs.columns, index=Xs.index)
            imp = sv.abs().mean()
            imp_rows += [{"target": target, "set": s, "feature": f, "group": group_of[f],
                          "mean_abs_shap": imp[f]} for f in sv.columns]
            for g, fs in SHAP_GROUPS.items():
                fs = [f for f in fs if f in sv.columns]
                if fs:
                    grp_rows.append({"target": target, "set": s, "group": g, "n_features": len(fs),
                                     "mean_abs_shap": sv[fs].sum(axis=1).abs().mean()})
            part = pd.concat([sv.head(SHAP_PLOT_ROWS).add_prefix("shap_"),
                              Xs.head(SHAP_PLOT_ROWS).add_prefix("value_")], axis=1)
            part.insert(0, "set", s)
            part.insert(0, "target", target)
            plot_parts.append(part)
            print(f"shap {s} {short}: {(time.time() - t0) / 60:.1f} min")
            del model
    groups = pd.DataFrame(grp_rows)
    groups["share"] = groups["mean_abs_shap"] / groups.groupby(["target", "set"])["mean_abs_shap"].transform("sum")
    return pd.DataFrame(imp_rows), groups, pd.concat(plot_parts)

# --- Post hoc benchmark (Step 9b) ---------------------------------------------------------
def posthoc_table(data, preds, n_boot=1000):
    """Post hoc comparisons with the field-size-aware odds benchmark A+ (added after the SHAP results).
    reduction = log-loss of the reference minus log-loss of the model; positive means the model is better."""
    rid = data["rid"].to_numpy()
    rows = []
    for short, target in TARGETS.items():
        y = data[target].to_numpy()
        pairs = [(f"aplus_A_{short}", f"logistic_A_{short}")]
        pairs += [(f"{c}_C_{short}", f"aplus_A_{short}") for c in ("logistic", "rf", "lgb")]
        for new, ref in pairs:
            l_ref, l_new = row_log_loss(y, preds[ref]), row_log_loss(y, preds[new])
            diff, (lo, hi) = race_bootstrap(l_ref, l_new, rid, n_boot=n_boot, seed=SEED)
            _, z, p = dm_test(l_ref, l_new, rid)
            rows.append({"target": target, "model": model_label(new), "reference": model_label(ref),
                         "post_hoc": True, "ll_reference": l_ref.mean(), "ll_model": l_new.mean(),
                         "reduction": diff, "ci_low": lo, "ci_high": hi, "z": z, "p_value": p})
    return pd.DataFrame(rows)

# --- Sensitivity analyses (Step 10) ----------------------------------------
def sensitivity_rows(data, preds, variant, n_boot=1000):
    """The two primary comparisons and the post hoc place comparison with A+, for one variant.
    Reading: null if the interval includes zero; otherwise worse (below zero), negligible (under 0.001)
    or relevant (0.001 or more)."""
    comparisons = [("win", "logistic_C", "logistic_A", False),
                   ("place", "lgb_C", "logistic_A", False),
                   ("place", "lgb_C", "aplus_A", True)]
    rid = data["rid"].to_numpy()
    rows = []
    for short, new, ref, post_hoc in comparisons:
        y = data[TARGETS[short]].to_numpy()
        l_ref = row_log_loss(y, preds[f"{ref}_{short}"])
        l_new = row_log_loss(y, preds[f"{new}_{short}"])
        diff, (lo, hi) = race_bootstrap(l_ref, l_new, rid, n_boot=n_boot, seed=SEED)
        _, z, p = dm_test(l_ref, l_new, rid)
        if lo <= 0 <= hi:
            reading = "null"
        elif hi < 0:
            reading = "worse"
        else:
            reading = "negligible" if diff < 0.001 else "relevant"
        rows.append({"variant": variant, "target": short, "model": model_label(f"{new}_{short}"),
                     "reference": model_label(f"{ref}_{short}"), "post_hoc": post_hoc,
                     "n_rows": len(data), "n_races": data["rid"].nunique(),
                     "ll_reference": l_ref.mean(), "ll_model": l_new.mean(), "reduction": diff,
                     "ci_low": lo, "ci_high": hi, "z": z, "p_value": p, "reading": reading})
    return pd.DataFrame(rows)