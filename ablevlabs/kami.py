"""
Kami - a friendly machine-learning library for beginners.

Kami doesn't replace scikit-learn. It wraps it and does two things sklearn won't:
  1. Catches the classic beginner mistakes for you (and explains them in plain English).
  2. Teaches you what's happening as it happens, so you get smarter while you use it.

New here? Run  kami.info()  for a quick getting-started guide.
Got a data file? Run  df = kami.load("yourfile.xlsx")  - it opens CSV, Excel, JSON,
Parquet, and more, and tells you what to install if a format needs a helper package.
"""

from __future__ import annotations

import inspect
import os
import re
import sys
import textwrap
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    cross_val_predict,
    StratifiedKFold,
    KFold,
)
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import (LogisticRegression, LinearRegression,
                                  Ridge, Lasso, RidgeCV, LassoCV)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.metrics import (
    accuracy_score,
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


# --- how much does Kami explain? ---------------------------------------------
# How much kami says. 'deep' and 'teacher' are the same level - 'teacher' came
# first and still works, but nobody guessed the name, so 'deep' is the one the
# output advertises. 'brief' is an alias for 'guide' for the same reason.
#
# The default is 'guide', and the rule for what belongs there is: findings and
# the next command, nothing else. Anything that explains a CONCEPT rather than
# reporting a FACT about this dataset goes to level 2, where someone can ask
# for it. Long teaching passages printed on every run stop being read.
_LEVELS = {"silent": 0, "brief": 1, "guide": 1, "teacher": 2, "deep": 2}


# --- typewriter effect (optional - Kami "speaks" one character at a time) -----
_TYPEWRITER = False     # is the effect on?
_TYPE_SPEED = 0.03      # seconds per character (smaller = faster)


def set_typing(on: bool = True, speed: float = 0.03) -> None:
    """Turn Kami's typewriter effect on/off, and set its speed (seconds per character).

    Example:
        kami.set_typing(True)         # on, at the default speed
        kami.set_typing(True, 0.01)   # on, but faster
        kami.set_typing(False)        # back to instant
    """
    global _TYPEWRITER, _TYPE_SPEED
    _TYPEWRITER = on
    _TYPE_SPEED = speed


def _emit(message: str) -> None:
    """Print one line - as a typewriter if enabled and we're in a real terminal."""
    if _TYPEWRITER and sys.stdout.isatty():
        for ch in message:
            print(ch, end="", flush=True)
            time.sleep(_TYPE_SPEED)
        print()
    else:
        print(message)


def _say(message: str, explain: str, needed: int) -> None:
    """Print a message only when the chosen explain level is high enough."""
    if _LEVELS.get(explain, 1) >= needed:
        _emit(message)


def _wrap(text: str, indent: str = "      ", width: int = 78, first: str = "") -> str:
    """Wrap a long prose message so no line runs off the side of the screen.

    `first` is the indent for the first line; `indent` is for wrapped continuation
    lines (so they line up neatly under the text).
    """
    return textwrap.fill(
        text.strip(),
        width=width,
        initial_indent=first,
        subsequent_indent=indent,
        break_long_words=False,
        break_on_hyphens=False,
    )


def _in_jupyter() -> bool:
    """True if we're running inside a Jupyter/IPython notebook (so rich tables render)."""
    try:
        from IPython import get_ipython
        return get_ipython() is not None
    except Exception:
        return False


def _check_explain(explain: str) -> str:
    if explain not in _LEVELS:
        raise ValueError(
            f"explain must be one of {sorted(set(_LEVELS))}, but you passed "
            f"'{explain}'.\n"
            "   'silent' - say nothing\n"
            "   'guide'  - findings and the next step (the default)\n"
            "   'deep'   - the above, plus why each concept matters"
        )
    return explain


_LAST_DF = None
_OMITTED = object()   # marker for "the caller didn't pass a dataframe at all"


def _use_df(data):
    """Remember a passed DataFrame (used after load), returning it unchanged."""
    global _LAST_DF
    if isinstance(data, pd.DataFrame):
        _LAST_DF = data
    return data


def _resolve_df(data, func: str):
    """Resolve the dataframe for look()/train().

    - omitted entirely  -> reuse the last dataframe Kami saw (the convenience case)
    - a real DataFrame  -> use it and remember it
    - an explicit None  -> leave it for _require_dataframe to explain the overwrite trap
    """
    global _LAST_DF
    if data is _OMITTED:
        if isinstance(_LAST_DF, pd.DataFrame):
            return _LAST_DF
        raise ValueError(
            f"{func} needs a dataset, and I don't have one remembered yet.\n"
            "   Load one first, then call it:\n"
            "       df = kami.load('yourfile.csv')\n"
            f"       {func}(df)"
        )
    if isinstance(data, pd.DataFrame):
        _LAST_DF = data
    return data


def _require_dataframe(data, func: str) -> None:
    """Raise a clear, recovery-oriented error if `data` is not a usable DataFrame.

    The common beginner trap is overwriting df with the output of a function that
    only shows information (look/audit/charts return nothing), which sets df to None.
    """
    if data is None:
        raise ValueError(
            f"Your data is empty (None), so {func} can't run.\n\n"
            "   Most likely df got overwritten. Writing  df = kami.look(df)  (or\n"
            "   df = kami.audit(df), or df = a chart) sets df to None, because those\n"
            "   SHOW you information instead of handing your data back.\n\n"
            "   Fix - reload your data, then use that variable as-is (don't reassign it):\n"
            "       df = kami.load('yourfile.csv')\n"
            "       kami.look(df)          # just look - do NOT write  df = kami.look(df)\n"
            "       result = kami.train(df, target='...')"
        )
    if not isinstance(data, pd.DataFrame):
        raise ValueError(
            f"{func} needs your data as a table (a pandas DataFrame), usually the df you "
            f"got back from kami.load(...).\n"
            f"   You passed a {type(data).__name__} instead."
        )


def _step(number: int, title: str, explain: str) -> None:
    """Print a blank line + a section header, so the output is easy to follow."""
    _say("", explain, 1)
    _say(f"--- STEP {number} of 4: {title} ---", explain, 1)


# --- little helpers that do the "smart" work (no AI needed) ------------------


_CURRENCY_CHARS = "$\u20ac\u00a3\u00a5\u20b9\u20bd"          # $ EUR GBP JPY INR RUB
_CURRENCY_CODES = {"usd", "eur", "gbp", "jpy", "cad", "aud", "chf", "cny",
                   "inr", "rub", "brl", "mxn", "krw", "sgd", "hkd", "nzd"}
_NULL_TOKENS = {"", "na", "n/a", "null", "none", "nan", "nat", "-", "--", ".",
                "?", "??", "missing", "unknown", "<na>", "#n/a", "n.a.", "tbd"}
_THOUSANDS_RE = re.compile(r"^\d{1,3}(,\d{3})+$")           # 1,234  /  12,345,678
_THOUSANDS_DEC_RE = re.compile(r"^\d{1,3}(,\d{3})+\.\d+$")  # 1,234.56
_DECIMAL_COMMA_RE = re.compile(r"^\d+,\d{1,2}$")            # 49,99  (european decimal)
_NUMERIC_TEXT_MIN = 0.90   # a text column converts to numbers if >= this share parse


def _strip_number_decorations(series: pd.Series) -> pd.Series:
    """Strip currency symbols/codes, thousands commas, %, accounting parentheses and
    spaces so numbers hidden in text can be parsed. Conservative: '1,234' loses the
    comma (thousands) but '49,99' becomes '49.99' (decimal comma)."""
    def one(x):
        if not isinstance(x, str):
            return x
        t = x.replace("\u00a0", " ").strip()
        if not t:
            return x
        neg = False
        if t.startswith("(") and t.endswith(")"):       # (50) -> -50  (accounting)
            t = t[1:-1].strip()
            neg = True
        parts = t.split()
        if len(parts) >= 2 and parts[-1].lower() in _CURRENCY_CODES:
            t = " ".join(parts[:-1]).strip()
        elif len(parts) >= 2 and parts[0].lower() in _CURRENCY_CODES:
            t = " ".join(parts[1:]).strip()
        if t and t[0] in _CURRENCY_CHARS:
            t = t[1:].strip()
        if t and t[-1] in _CURRENCY_CHARS:
            t = t[:-1].strip()
        if t.endswith("%"):
            t = t[:-1].strip()
        if t.startswith("+"):
            t = t[1:].strip()
        core = t[1:] if t.startswith("-") else t
        if _THOUSANDS_RE.match(core) or _THOUSANDS_DEC_RE.match(core):
            t = t.replace(",", "")
        elif _DECIMAL_COMMA_RE.match(core):
            t = t.replace(",", ".")
        if neg and t and not t.startswith("-"):
            t = "-" + t
        return t
    return series.map(one)


def _coerce_numeric_text(series: pd.Series) -> pd.Series:
    """Best-effort convert a text series to numbers, after stripping symbols like $ , %."""
    return pd.to_numeric(_strip_number_decorations(series), errors="coerce")


def _numeric_text_fraction(series: pd.Series) -> float:
    """Fraction of non-blank values that become real numbers once symbols are stripped.

    On big columns this samples (the per-value parsing is Python-level), so the many
    detection/ranking calls in look/report/recommend stay fast on large datasets.
    """
    nn = series.dropna()
    if len(nn) == 0:
        return 0.0
    if len(nn) > 3000:
        nn = nn.sample(3000, random_state=0)
    return float(_coerce_numeric_text(nn).notna().sum()) / len(nn)


def _detect_task(y: pd.Series, override: str | None) -> str:
    """Guess whether this is classification or regression - just by looking at the target."""
    if override in ("classification", "regression"):
        return override
    if override is not None:
        raise ValueError("task must be 'classification', 'regression', or None.")

    n_unique = y.nunique(dropna=True)
    if not pd.api.types.is_numeric_dtype(y):
        # numbers hidden in text (e.g. "$23,000")? judge by the numbers, not the text
        if not pd.api.types.is_bool_dtype(y) and _numeric_text_fraction(y) >= _NUMERIC_TEXT_MIN:
            y = _coerce_numeric_text(y)
            n_unique = y.nunique(dropna=True)
        else:
            return "classification"
    if pd.api.types.is_float_dtype(y) and n_unique > 15:
        return "regression"
    if n_unique <= 15:
        return "classification"
    return "regression"


def _model_task(name) -> str | None:
    """Which task a model name implies (regression/classification), or None if unknown."""
    if not isinstance(name, str):
        return None
    n = name.strip().lower()
    if n.endswith("regressor") or n in ("linearregression", "ridge", "lasso", "svr"):
        return "regression"
    if n.endswith("classifier") or n in ("logisticregression", "gaussiannb", "svc"):
        return "classification"
    return None


def _interpret_score(task: str, score: float, baseline: float = None):
    """Turn a raw score into a plain-English verdict: (short_label, one-sentence meaning).

    These bands are rough rules of thumb, not hard rules - they're here to give a
    beginner a feel for whether a score is good, not to be the final word.
    """
    if task == "regression":
        if score <= 0:
            return ("No signal", "no better than guessing the average every time")
        if score >= 0.90:
            return ("Excellent", "explains almost all of what makes the target change")
        if score >= 0.75:
            return ("Strong", "explains most of what makes the target change")
        if score >= 0.50:
            return ("Moderate", "explains a fair amount, but misses a lot")
        if score >= 0.25:
            return ("Weak", "captures only a little of what drives the target")
        return ("Very weak", "barely better than guessing the average")
    base = baseline if baseline is not None else 0.0
    gap = score - base
    if gap <= 0.01:
        return ("Weak", f"barely better than always guessing the most common answer ({base:.0%})")
    if gap <= 0.05:
        return ("Moderate", f"a little better than always guessing the most common answer ({base:.0%})")
    if gap <= 0.15:
        return ("Good", "clearly better than just guessing")
    return ("Excellent", "much better than just guessing")


_ID_NAME_HINTS = ("email", "username", "user_name", "phone_number",
                  "phonenumber", "ssn", "uuid", "guid")


def _find_id_like(X: pd.DataFrame) -> list[str]:
    """Find columns that look like row identifiers, not real features."""
    suspects = []
    n = len(X)
    for col in X.columns:
        name = str(col).lower().replace(" ", "")
        looks_named_like_id = (
            name == "id" or name.endswith("_id") or name.endswith("id")
            or any(hint in name for hint in _ID_NAME_HINTS)
        )
        all_values_unique = X[col].nunique(dropna=True) == n
        is_float = pd.api.types.is_float_dtype(X[col])
        looks_like_email = False
        if not pd.api.types.is_numeric_dtype(X[col]) \
                and not pd.api.types.is_datetime64_any_dtype(X[col]):
            vals = X[col].dropna().astype(str)
            if len(vals) and vals.str.contains("@").mean() > 0.8:
                looks_like_email = True
        if looks_named_like_id or looks_like_email or (all_values_unique and not is_float):
            suspects.append(col)
    return suspects


def _baseline_rmse(y) -> float:
    """Typical error of always guessing the average - the standard deviation.

    Classification has always been told what guessing looks like ("beats the
    most common answer"). Regression was handed an R2 and nothing to judge it
    against, which is a large part of why a perfectly reasonable score can
    look wrong.
    """
    return float(np.std(np.asarray(y, dtype=float)))


def _explain_baseline(baseline: float, rmse: float, explain: str) -> None:
    """Put the model's error beside the do-nothing baseline, in words.

    Lives in one function because both the holdout and the cross-validation
    paths print a regression scorecard, and two copies of this would drift.
    """
    if not baseline or baseline <= 0 or rmse is None:
        return
    closer = 1 - (rmse / baseline)
    _say(
        _wrap(
            f"   Read those two together: always guessing the average would "
            f"miss by about {baseline:,.0f}, and your model misses by about "
            f"{rmse:,.0f} - "
            + (f"{closer:.0%} closer."
               if closer > 0.005 else
               "which is NO BETTER than guessing. The model hasn't found "
               "anything usable in these columns."),
            first="   ", indent="   ",
        ),
        explain, 1,
    )
    _say(
        _wrap(
            "That comparison is exactly what R2 measures. R2 = 0 means you "
            "only matched the always-guess-the-average baseline; R2 = 1 means "
            "perfect; a negative R2 means you would have done better by "
            "guessing.",
            first="    ", indent="    ",
        ),
        explain, 2,
    )


def _warn_duplicate_rows(X: pd.DataFrame, y: pd.Series, target: str,
                         explain: str) -> int:
    """Flag repeated rows, which make every score that follows too generous.

    Two shapes, and they mean different things:

      identical everywhere       a copy. Cross-validation grades the model on
                                 a row it memorised from the training fold.

      identical features, but    contradictory records. No model can tell them
      a different answer         apart, so they cap the achievable score - and
                                 usually mean two different things got merged
                                 into one table.

    Returns the number of full duplicates, mostly so tests can assert on it.
    """
    frame = X.copy()
    frame[target] = y.values

    full = int(frame.duplicated().sum())
    feature_only = int(X.duplicated().sum())
    conflicting = feature_only - full
    n = len(frame)
    if n == 0 or (full == 0 and conflicting == 0):
        return 0

    if full:
        share = full / n
        _say(
            _wrap(
                f"Kami: HEADS UP - {full:,} of your {n:,} rows ({share:.0%}) are "
                f"exact copies of another row. The score below will be too "
                f"generous: when the same row appears in both the training and "
                f"testing halves, the model is graded on something it has "
                f"already memorised."
            ),
            explain, 1,
        )
        _say(
            _wrap(
                f"   If the repeats aren't meaningful, drop them and re-run:\n"
                f"       df = df.drop_duplicates()\n"
                f"       result = kami.train(df, target='{target}')\n"
                f"   Then compare the two scores. The gap is what the copies "
                f"were worth.",
                first="   ", indent="   ",
            ),
            explain, 1,
        )
        _say(
            _wrap(
                "I'm telling you rather than deleting them, because repeats are "
                "sometimes real - two houses can genuinely share every listed "
                "feature. That's your call to make, not mine.",
                first="    ", indent="    ",
            ),
            explain, 2,
        )

    if conflicting:
        _say(
            _wrap(
                f"Kami: {conflicting:,} row(s) have identical columns but a "
                f"DIFFERENT '{target}'. Nothing can tell those apart, so they "
                f"put a ceiling on any score - it usually means a column that "
                f"would separate them is missing, or two datasets got merged."
            ),
            explain, 1,
        )
    return full


_CORR_HIGH = 0.80        # worth mentioning
_CORR_SEVERE = 0.95      # the two columns are effectively the same thing


def _find_correlated_pairs(X: pd.DataFrame, threshold: float = _CORR_HIGH,
                           max_cols: int = 200) -> list:
    """Pairs of numeric columns that move together, strongest first.

    Why this matters more than it looks: when two columns carry nearly the
    same information, the model cannot tell which one is doing the work. It
    splits the credit between them, and the split is arbitrary - retrain with
    a different seed and the order can change.

    That makes a feature-importance ranking LOOK wrong. Someone who knows
    square footage drives house price sees it share the top with bedrooms and
    bathrooms, and concludes the model is broken. It isn't; the three columns
    are telling it the same story and it has no way to attribute the credit.

    Worth knowing: permutation importance does NOT fix this. Shuffle square
    footage and bedrooms quietly covers for it, so both look unimportant -
    which is arguably a worse lie. The honest answer is to SAY the columns are
    entangled, not to pick a winner.

    Returns (col_a, col_b, r) sorted by |r| descending.
    """
    num = X.select_dtypes(include="number")
    # A wide one-hot frame makes this O(n^2) for no benefit - dummy columns are
    # correlated by construction and nobody needs telling.
    if num.shape[1] < 2 or num.shape[1] > max_cols:
        return []

    try:
        corr = num.corr(numeric_only=True).abs()
    except Exception:                                        # noqa: BLE001
        return []

    pairs = []
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = corr.loc[a, b]
            if pd.notna(r) and r >= threshold:
                pairs.append((a, b, float(r)))
    pairs.sort(key=lambda t: -t[2])
    return pairs


def _name_leak_suspects(target, feature_cols) -> list:
    """Columns whose NAME looks derived from the target (e.g. target 'price' -> 'price_k')."""
    t = str(target).lower()
    out = []
    for c in feature_cols:
        cl = str(c).lower()
        if cl == t:
            continue
        tokens = cl.replace("-", " ").replace("_", " ").split()
        if t in tokens or (len(t) >= 4 and (cl.startswith(t) or cl.endswith(t))):
            out.append(c)
    return out


def _text_columns(X: pd.DataFrame) -> list:
    """Non-numeric, non-bool, non-date columns (the ones that need encoding)."""
    return [
        c
        for c in X.columns
        if not pd.api.types.is_numeric_dtype(X[c])
        and not pd.api.types.is_bool_dtype(X[c])
        and not pd.api.types.is_datetime64_any_dtype(X[c])
    ]


def _safe_to_datetime(series: pd.Series) -> pd.Series:
    """Coerce to datetime, surviving pandas' 'mixed timezones' and other parse errors.

    Messy real-world columns can make pd.to_datetime RAISE even with errors='coerce'
    (e.g. when values look like timestamps with different timezone offsets). This always
    returns a tz-naive datetime Series, with NaT where a value can't be parsed.
    """
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        try:
            dt = pd.to_datetime(series, errors="coerce")
        except Exception:
            try:
                dt = pd.to_datetime(series, errors="coerce", utc=True)
            except Exception:
                return pd.Series(pd.NaT, index=series.index)
    if getattr(dt.dtype, "tz", None) is not None:
        try:
            dt = dt.dt.tz_localize(None)
        except Exception:
            try:
                dt = dt.dt.tz_convert(None)
            except Exception:
                return pd.Series(pd.NaT, index=series.index)
    return dt


def _add_date_parts(X: pd.DataFrame, cols) -> pd.DataFrame:
    """Replace each named date column with numeric year/month/day/day-of-week columns."""
    X = X.copy()
    for col in cols:
        if col not in X.columns:
            continue
        dt = _safe_to_datetime(X[col])
        X[f"{col}_year"] = dt.dt.year
        X[f"{col}_month"] = dt.dt.month
        X[f"{col}_day"] = dt.dt.day
        X[f"{col}_dayofweek"] = dt.dt.dayofweek
        X = X.drop(columns=[col])
    return X


def _engineer_dates(X: pd.DataFrame, explain: str):
    """Turn date columns into numbers a model can learn from. Returns (X, date_cols)."""
    date_cols = [c for c in X.columns if pd.api.types.is_datetime64_any_dtype(X[c])]
    if not date_cols:
        return X, []
    X = _add_date_parts(X, date_cols)
    _say(
        _wrap(
            f"Kami: Turned date column(s) {date_cols} into numbers the model can use "
            f"(year, month, day, and day-of-week)."
        ),
        explain, 1,
    )
    _say(
        _wrap(
            "Models can't read a raw date, but the pieces of one - the month, the weekday - "
            "often carry the real pattern (think seasonality, or weekends vs weekdays).",
            first="    ", indent="    ",
        ),
        explain, 2,
    )
    return X, date_cols


def _handle_missing(X: pd.DataFrame, explain: str, target: str):
    """Fill missing values: numbers with the median, text with the word 'Missing'.

    Announces exactly which columns were filled and with what, so nothing is hidden.
    Returns (filled_X, fill_values) where fill_values maps column -> value used.
    """
    per_col = X.isna().sum()
    cols = per_col[per_col > 0]
    if len(cols) == 0:
        return X, {}
    X = X.copy()
    fill_values = {}
    notes = []
    for col, n in cols.items():
        if pd.api.types.is_numeric_dtype(X[col]):
            fill = X[col].median()
            X[col] = X[col].fillna(fill)
            fill_values[col] = float(fill) if pd.notna(fill) else 0
            notes.append(f"      - {col}: {int(n)} blank(s) filled with the median ({fill:g})")
        else:
            X[col] = X[col].fillna("Missing")
            fill_values[col] = "Missing"
            notes.append(f'      - {col}: {int(n)} blank(s) filled with "Missing" (its own category)')
    _say(
        'Kami: Filled the missing values for you (numbers with the median, text with "Missing"):',
        explain,
        1,
    )
    for note in notes:
        _say(note, explain, 1)
    _say("      Prefer to drop the rows with blanks instead? Re-run with this exact line:", explain, 1)
    _say(f"          result = kami.train(df, target='{target}', missing='drop')", explain, 1)
    _say("      (To see exactly what was filled in, check result.fill_values after training.)", explain, 1)
    _say(
        _wrap(
            "Filling keeps all your rows - usually more for the model to learn from - but it "
            "does put in values that weren't really there. The more of a column is blank, the more "
            "that matters, so it's worth a glance at the counts above.",
            first="    ", indent="    ",
        ),
        explain,
        2,
    )
    return X, fill_values


def _apply_missing_policy(X, y, missing, explain, target):
    """Handle missing values in the FEATURES according to the user's choice.

    missing="fill" -> numbers -> median, text -> "Missing"  (the default)
    missing="drop" -> remove rows that have any missing value
    missing="ask"  -> stop and make the user decide
    Returns (X, y, fill_values).
    """
    if missing not in ("ask", "fill", "drop"):
        raise ValueError(
            f"missing must be 'ask', 'fill', or 'drop', but you passed '{missing}'."
        )

    # a column that is 100% empty carries no information and can't be filled
    # (it has no median), so drop it up front - whatever the policy is.
    per_col = X.isna().sum()
    fully_empty = [c for c in X.columns if int(per_col[c]) == len(X)]
    if fully_empty:
        X = X.drop(columns=fully_empty)
        _say(
            f"Kami: Dropped column(s) {fully_empty} - they're completely empty, "
            f"so there's nothing in them to learn from.",
            explain,
            1,
        )
        per_col = X.isna().sum()

    cols_with_missing = per_col[per_col > 0]
    if len(cols_with_missing) == 0:
        return X, y, {}

    if missing == "ask":
        lines = "\n".join(
            f"   - {col}: {int(n)} missing" for col, n in cols_with_missing.items()
        )
        raise ValueError(
            "Kami found missing values and needs YOU to decide how to handle them.\n"
            "How they're handled changes your results, so this choice is yours, not mine:\n\n"
            f"{lines}\n\n"
            "Copy ONE of these into your train() call:\n\n"
            f'   result = kami.train(df, target="{target}", missing="fill")\n'
            '       -> fills the blanks (numbers with the median, text with "Missing").\n'
            "          Fast, but it can invent data that was never really there.\n\n"
            f'   result = kami.train(df, target="{target}", missing="drop")\n'
            "       -> removes the rows that have a missing value."
        )

    if missing == "fill":
        X, fill_values = _handle_missing(X, explain, target)
        return X, y, fill_values

    # missing == "drop"
    before = len(X)
    keep = ~X.isna().any(axis=1)
    X, y = X[keep], y[keep]
    removed = before - len(X)
    if len(X) == 0:
        raise ValueError(
            "Dropping rows with missing values removed ALL of your data. "
            "Try missing='fill' instead, or clean the data first."
        )
    _say(
        f"Kami: Dropped {removed} row(s) that had missing values "
        f"(you chose missing=\"drop\").",
        explain,
        1,
    )
    return X, y, {}


def _apply_cat_grouping(X: pd.DataFrame, cat_keep: dict) -> pd.DataFrame:
    """Collapse any category not in the kept list (learned at training time) to 'Other'.
    Used so new/rare categories at predict time map the same way they did in training."""
    for col, keep in cat_keep.items():
        if col in X.columns:
            X[col] = X[col].where(X[col].isin(keep), other="Other")
    return X


def _encode_categoricals(X: pd.DataFrame, explain: str):
    """One-hot encode text columns. Very high-cardinality columns are first reduced to
    their most common categories (the rest grouped as 'Other') so the feature matrix
    doesn't explode. Returns (encoded_X, cat_keep) where cat_keep records what was kept."""
    X = X.copy()
    bool_cols = [c for c in X.columns if pd.api.types.is_bool_dtype(X[c])]
    for col in bool_cols:
        X[col] = X[col].astype(int)

    text_cols = _text_columns(X)
    if not text_cols:
        return X, {}
    cat_keep = {}
    top_n = 30
    for col in text_cols:
        n_distinct = int(X[col].nunique(dropna=True))
        if n_distinct > 50:
            keep = list(X[col].value_counts().head(top_n).index)
            cat_keep[col] = keep
            X[col] = X[col].where(X[col].isin(keep), other="Other")
            _say(
                _wrap(
                    f"Kami: Column '{col}' had {n_distinct} categories - I kept the "
                    f"{top_n} most common and grouped the rest as 'Other', so it doesn't "
                    f"explode into hundreds of columns.",
                    first="", indent="      ",
                ),
                explain,
                1,
            )
    X = pd.get_dummies(X, columns=text_cols, dtype=int)
    _say(
        _wrap(
            f"Kami: Turned text column(s) {text_cols} into numbers so the model can use them.",
            first="", indent="      ",
        ),
        explain,
        1,
    )
    _say(
        _wrap(
            'Models do maths, not words. "One-hot encoding" makes a yes/no column '
            "for each category - e.g. plan='Pro' becomes plan_Pro = 1.",
            first="    ", indent="    ",
        ),
        explain,
        2,
    )
    return X, cat_keep


def _check_size(n_rows: int, explain: str) -> None:
    if n_rows < 50:
        _say(
            _wrap(
                f"Kami: Only {n_rows} rows of data. That's quite small - the model "
                f"may be unreliable. Treat results as a rough first look.",
                first="", indent="      ",
            ),
            explain,
            1,
        )


def _check_imbalance(y: pd.Series, explain: str) -> None:
    counts = y.value_counts(normalize=True)
    biggest = counts.iloc[0]
    if biggest > 0.80:
        top = counts.index[0]
        _say(
            _wrap(
                f"Kami: Your classes are imbalanced - '{top}' is {biggest:.0%} of the "
                f"data. Accuracy can look great just by always guessing '{top}'."
            ),
            explain,
            1,
        )
        _say(
            _wrap(
                "With imbalance, high accuracy can be a trap. Later, look at "
                "precision/recall per class, not just the overall score.",
                first="    ", indent="    ",
            ),
            explain,
            2,
        )


# --- the model menu: by family, by name, with one recommended default --------
# Models are grouped by family for display, flattened for name lookup.
_MODEL_GROUPS = {
    "regression": {
        "Linear models": ["LinearRegression", "Ridge", "Lasso"],
        "Neighbours": ["KNeighborsRegressor"],
        "Support vector": ["SVR"],
        "Tree-based & ensemble": [
            "DecisionTreeRegressor",
            "RandomForestRegressor",
            "GradientBoostingRegressor",
            "HistGradientBoostingRegressor",
        ],
        "Neural network": ["MLPRegressor"],
    },
    "classification": {
        "Linear models": ["LogisticRegression"],
        "Naive Bayes": ["GaussianNB"],
        "Neighbours": ["KNeighborsClassifier"],
        "Support vector": ["SVC"],
        "Tree-based & ensemble": [
            "DecisionTreeClassifier",
            "RandomForestClassifier",
            "GradientBoostingClassifier",
            "HistGradientBoostingClassifier",
        ],
        "Neural network": ["MLPClassifier"],
    },
}

_MODELS_BY_NAME = {
    "regression": {
        "LinearRegression": LinearRegression,
        # RidgeCV/LassoCV, not Ridge/Lasso. Both have a penalty strength
        # (alpha) that has to be chosen, and sklearn's default of 1.0 is a
        # placeholder, not a recommendation - on a benchmark where the answer
        # was literally a straight line, a default-alpha Lasso scored 0.799
        # while LinearRegression scored 0.998. The penalty was eating the
        # real signal.
        #
        # The CV variants pick alpha by cross-validating on the training data,
        # which is what a data scientist does by hand. Users still ask for
        # "Ridge" and "Lasso"; _model_label reports them under those names.
        "Ridge": RidgeCV,
        "Lasso": LassoCV,
        "KNeighborsRegressor": KNeighborsRegressor,
        "SVR": SVR,
        "DecisionTreeRegressor": DecisionTreeRegressor,
        "RandomForestRegressor": RandomForestRegressor,
        "GradientBoostingRegressor": GradientBoostingRegressor,
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor,
        "MLPRegressor": MLPRegressor,
    },
    "classification": {
        "LogisticRegression": LogisticRegression,
        "GaussianNB": GaussianNB,
        "KNeighborsClassifier": KNeighborsClassifier,
        "SVC": SVC,
        "DecisionTreeClassifier": DecisionTreeClassifier,
        "RandomForestClassifier": RandomForestClassifier,
        "GradientBoostingClassifier": GradientBoostingClassifier,
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier,
        "MLPClassifier": MLPClassifier,
    },
}

_RECOMMENDED = {
    "regression": "RandomForestRegressor",
    "classification": "RandomForestClassifier",
}

# a few models need non-default settings to behave well for beginners
_MODEL_KWARGS = {
    # 1000 wasn't enough - the benchmark threw ConvergenceWarning on three
    # separate datasets. An unconverged model is reporting a score for a fit
    # it never finished.
    "MLPRegressor": {"max_iter": 3000},
    "MLPClassifier": {"max_iter": 3000},
    "LogisticRegression": {"max_iter": 1000},
    # sklearn's RidgeCV default only tries (0.1, 1.0, 10.0) - three values,
    # spanning two orders of magnitude. Far too narrow to find the right
    # penalty for arbitrary data.
    "RidgeCV": {"alphas": np.logspace(-3, 3, 25)},
    # LassoCV builds its own alpha path from the data, which is the right
    # behaviour, and 100 candidates is already its default - passing
    # n_alphas explicitly only earned a deprecation warning (sklearn 1.7
    # folded it into `alphas`). It just needs room to converge on
    # correlated columns.
    "LassoCV": {"max_iter": 5000},
}


def _instantiate(model_class, random_state):
    """Create a model, applying any helpful defaults and random_state if supported."""
    kwargs = dict(_MODEL_KWARGS.get(model_class.__name__, {}))
    if "random_state" in inspect.signature(model_class).parameters:
        kwargs["random_state"] = random_state
    return model_class(**kwargs)


# Models that compare rows by distance. Without scaling, a column measured in
# thousands drowns out one measured in single digits purely by being bigger.
_SCALE_DISTANCE = {"KNeighborsRegressor", "KNeighborsClassifier", "SVR", "SVC",
                   "MLPRegressor", "MLPClassifier"}

# Models with a penalty term. This is NOT cosmetic - it changes the answer.
#
# Ridge penalises the sum of SQUARED coefficients, Lasso the sum of their
# absolute values. Either way the penalty is applied to the coefficients as
# they come, and a coefficient's size depends on its column's units. Price in
# dollars (0-500000) earns a tiny coefficient; age in years (0-100) earns a
# large one. The penalty then falls almost entirely on age, regardless of
# which column actually predicts better - and Lasso will zero out whole
# features essentially by unit size.
#
# Standardising first puts every column on the same footing so the penalty
# reflects predictive value rather than choice of measurement unit. This is
# not a preference; sklearn's own user guide says to do it.
# NOTE the CV variants are listed too. _maybe_scale matches on the class's
# real name, so swapping Ridge -> RidgeCV silently dropped it out of this set
# and turned the scaling off - the models still scored well, because tuning
# alpha partly compensates, but the coefficients were back in raw units and
# feature_importance rightly refused to rank them. Caught by the unit tests,
# not by the benchmark: the scores looked fine while the model was wrong.
_SCALE_PENALISED = {"Ridge", "Lasso", "RidgeCV", "LassoCV", "ElasticNet",
                    "ElasticNetCV", "LogisticRegression", "LogisticRegressionCV",
                    "SGDRegressor", "SGDClassifier"}

_SCALE_MODELS = _SCALE_DISTANCE | _SCALE_PENALISED

# Models whose defaults assume the ANSWER is a small number.
#
# SVR's epsilon=0.1 means "errors under 0.1 don't count" - meaningless
# against a house price near 600,000. MLP's output layer can't reach that
# range at all. On a benchmark where every other model scored 0.98, these two
# scored -0.008 and -29.0, and kami reported that as their performance.
#
# It isn't. It's a units problem, and reporting it as a bad score teaches the
# beginner that SVR is a bad model rather than that it needs setting up.
# TransformedTargetRegressor scales y for fitting and converts the
# predictions back, so what comes out is still in the user's units.
_SCALE_TARGET = {"SVR", "MLPRegressor"}

_SCALE_REASON = {
    "distance": ("compares rows by distance, so otherwise a column with bigger "
                 "numbers would drown out the rest"),
    "penalised": ("shrinks its coefficients toward zero, and how hard each one "
                  "gets shrunk depends on that column's units - so without "
                  "scaling it would penalise a column for being measured in "
                  "small numbers rather than for being unhelpful"),
}


def _maybe_scale(estimator, explain, announce=True):
    """Wrap models that need a common scale in a StandardScaler pipeline.

    Two separate reasons, deliberately named separately in the explanation:
      distance-based (KNN/SVM/MLP) - scale changes which rows look similar
      penalised (Ridge/Lasso/ElasticNet/LogisticRegression) - scale changes
        which coefficients the penalty attacks

    Plain LinearRegression is left alone: ordinary least squares is
    scale-equivariant, so scaling changes the coefficients but not a single
    prediction. (Its coefficients still shouldn't be RANKED against each
    other unscaled - that's feature_importance's job to handle.)

    The scaler goes INSIDE a Pipeline so cross-validation refits it on each
    training fold. A scaler fitted on all the data before splitting would
    leak the test set's mean and standard deviation into training.
    """
    name = type(estimator).__name__
    if name not in _SCALE_MODELS and name not in _SCALE_TARGET:
        return estimator

    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    built = estimator
    if name in _SCALE_MODELS:
        why = _SCALE_REASON["distance" if name in _SCALE_DISTANCE
                            else "penalised"]
        if announce:
            _say(_wrap(
                f"Kami: Scaling your number columns to a common range first - "
                f"{name} {why}.",
                first="", indent="      "), explain, 1)
        built = Pipeline([("scale", StandardScaler()), ("model", estimator)])

    if name in _SCALE_TARGET:
        from sklearn.compose import TransformedTargetRegressor
        if announce:
            _say(_wrap(
                f"Kami: Also scaling the ANSWER column while I train - {name} "
                f"has built-in settings tuned for numbers near 1, so a target "
                f"measured in hundreds of thousands would defeat it before it "
                f"started. I convert the predictions back afterwards, so the "
                f"numbers you get out are in your original units.",
                first="", indent="      "), explain, 1)
            _say(_wrap(
                "Without this the model scores terribly and it looks like a "
                "bad choice of model. It isn't - it's a units problem, and "
                "that's a much more useful thing to know.",
                first="    ", indent="    "), explain, 2)
        built = TransformedTargetRegressor(regressor=built,
                                           transformer=StandardScaler())
    return built


def _unwrap_estimator(model):
    """Peel the wrappers off and return (estimator, was_feature_scaled).

    A model can end up inside two layers: a Pipeline that scales the feature
    columns, and a TransformedTargetRegressor that scales the answer. Both
    hide .coef_ and .feature_importances_, so anything that wants the real
    estimator has to unwrap - and doing that by hand in several places is how
    the layers get out of sync.
    """
    scaled = False
    try:
        from sklearn.compose import TransformedTargetRegressor
        from sklearn.pipeline import Pipeline
        # fitted TTRs expose regressor_; unfitted ones only regressor
        if isinstance(model, TransformedTargetRegressor):
            model = getattr(model, "regressor_", None) or model.regressor
        if isinstance(model, Pipeline):
            scaled = "scale" in model.named_steps
            model = model.named_steps.get("model", model)
    except Exception:                                        # noqa: BLE001
        pass
    return model, scaled


def _model_label(model) -> str:
    """Friendly model name, seeing through any scaling wrappers."""
    estimator, _ = _unwrap_estimator(model)
    name = type(estimator).__name__
    # RidgeCV/LassoCV are implementation details of "Ridge"/"Lasso" - kami
    # tunes the penalty for you, but you asked for Lasso and should see Lasso.
    return {"RidgeCV": "Ridge", "LassoCV": "Lasso"}.get(name, name)


def _resolve_model(model, task, random_state, explain, target, missing,
                   n_rows=None, n_text=None, n_numeric=None):
    """Turn the user's model choice into a ready-to-train model.

    `model` can be:
      - None           -> Kami picks the recommended default for you
      - a name string  -> e.g. "Ridge" (the names look() lists)
      - a real model   -> any sklearn-style object with .fit()/.predict()
    """
    valid = _MODELS_BY_NAME[task]

    if model is None:
        name = _RECOMMENDED[task]
        # This used to print five paragraphs justifying RandomForest on every
        # single run, which buried the fact that a choice was being made at
        # all - a user reported not realising they HAD a choice. Say plainly
        # that kami chose, name the alternative, and keep the reasoning in
        # suggest_model() where it belongs: a function you call when you are
        # actually deciding.
        _say("", explain, 1)
        _say(_wrap(
            f"   >> You did not pick a model, so kami chose {name} for you. "
            f"It is a good default, not the only answer.",
            first="   ", indent="      "), explain, 1)
        _say(f"      To choose yourself:  kami.suggest_model(df, "
             f"target='{target}')", explain, 1)
        _say("", explain, 1)

        # a plain-English reason that actually reflects THIS dataset
        reasons = []
        if n_text and n_numeric:
            reasons.append("your data mixes text and number columns, and it handles both together")
        elif n_text:
            reasons.append("your text columns become usable once encoded, and it copes with them well")
        elif n_numeric:
            reasons.append("it works well on number columns like yours")
        if n_rows is not None:
            if n_rows < 500:
                reasons.append("your dataset is small, where a forgiving model that rarely "
                               "overfits is a safe bet")
            elif n_rows >= 50000:
                reasons.append("your dataset is large enough for it to find rich patterns")
        reason_text = "; ".join(reasons) if reasons else "it's a dependable all-rounder"
        _say(
            _wrap(
                f"Why this one? Because {reason_text}. It captures non-linear "
                f"patterns, rarely overfits, and needs no tuning. Its cost: you "
                f"cannot read WHY it predicted something.",
                first="      ", indent="      ",
            ),
            explain,
            2,
        )
        _say(
            _wrap(
                "Deeper reason: a single decision tree asks yes/no questions to split the "
                "data; a random forest grows many such trees on random slices and averages "
                "them, which cancels out their individual mistakes. That averaging is why it "
                "rarely overfits and needs little tuning.",
                first="      ", indent="      ",
            ),
            explain,
            2,
        )
        return _maybe_scale(_instantiate(valid[name], random_state), explain)

    if isinstance(model, str):
        if model not in valid:
            raise ValueError(
                f"'{model}' isn't a model name I know for a {task} problem.\n"
                f"   Choose one of: {list(valid)}"
            )
        _say(f"Kami: Using {model} (the model you chose).", explain, 1)
        return _maybe_scale(_instantiate(valid[model], random_state), explain)

    _say(f"Kami: Using the {_model_label(model)} you passed in.", explain, 1)
    return model


# --- the result you get back -------------------------------------------------


def _example_scalar(s: pd.Series):
    """One clean, native-Python example value from a column (for predict() templates)."""
    nn = s.dropna()
    if len(nn) == 0:
        return 0
    v = nn.iloc[0]
    if isinstance(v, pd.Timestamp):
        return str(v.date())                 # clean 'YYYY-MM-DD' for the predict template
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, float):
        return round(v, 2)
    if isinstance(v, (int, str, bool)):
        return v
    return str(v)


def _input_example_text(input_example: dict, max_cols: int = 6) -> str:
    """Render an input example as a copy-paste Python dict literal (truncated if wide)."""
    items = list(input_example.items())
    body = ", ".join(f"{k!r}: {v!r}" for k, v in items[:max_cols])
    if len(items) > max_cols:
        body += ", ..."
    return "{" + body + "}"


def _edit_lines(input_columns: list, input_example: dict) -> str:
    """One or two concrete 'change this attribute' lines, preferring numeric columns."""
    numeric = [
        c for c in input_columns
        if isinstance(input_example.get(c), (int, float))
        and not isinstance(input_example.get(c), bool)
    ]
    pick = (numeric or list(input_columns))[:2]
    lines = []
    for i, c in enumerate(pick):
        v = input_example.get(c, 0)
        comment = "      # <- change this to whatever you want to test" if i == 0 else ""
        lines.append(f"          new_row[{c!r}] = {v!r}{comment}")
    return "\n".join(lines)


def _predict_example(input_columns: list, input_example: dict) -> str:
    """Numbered, copy-paste steps showing how to predict on a new row.

    For a few columns it shows a full dict you edit in place. For many columns it
    hands back an editable template (result.example_row()) and shows how to change
    any attribute by name. Always ends with print(...) so the prediction is visible.
    """
    predict_step = (
        "  3.  Predict - Kami shows the result in a highlighted block\n"
        "          predictions = kami.predict(result, new_row)"
    )
    if len(input_columns) <= 6:
        cols = ", ".join(str(c) for c in input_columns)
        return (
            "do this:\n\n"
            f"  1.  Build a row with your columns ({cols})\n"
            f"          new_row = {_input_example_text(input_example)}\n\n"
            "  2.  Change any values you want to test\n"
            "          (just edit the numbers/text inside new_row above)\n\n"
            f"{predict_step}"
        )
    edits = _edit_lines(input_columns, input_example)
    return (
        f"you have {len(input_columns)} input columns. Do this:\n\n"
        "  1.  Get a row template you can edit (all your columns, already filled in)\n"
        "          new_row = result.example_row()\n\n"
        "  2.  Change any attribute you want to test (any column works the same way)\n"
        f"{edits}\n\n"
        f"{predict_step}"
    )


class KamiResult:
    """What kami.train() hands back: a trained model plus everything you need to use it."""

    def __init__(
        self,
        model,
        task,
        model_name,
        score,
        feature_columns,
        target,
        id_cols,
        rmse=None,
        input_columns=None,
        input_example=None,
        fill_values=None,
        eval_actual=None,
        eval_pred=None,
        eval_proba=None,
        impute=None,
        text_cols=None,
        date_cols=None,
        cat_keep=None,
        n_rows=None,
        missing=None,
        validation="holdout",
        n_folds=None,
        random_state=None,
        test_size=None,
        baseline=None,
        confidence=None,
        confidence_reason=None,
        correlated_pairs=None,
    ):
        self.raw = model
        self.task = task
        self.model_name = model_name
        self.score = score
        self.rmse = rmse
        self.feature_columns = feature_columns
        self.target = target
        self._id_cols = id_cols
        self.input_columns = input_columns or []
        self._input_example = input_example or {}
        self.fill_values = fill_values or {}
        self._eval_actual = eval_actual      # true values from the held-out test rows
        self._eval_pred = eval_pred          # what the model predicted for those rows
        # predicted probabilities for those same rows, when the model can give them.
        # ROC AUC needs confidence scores, not just the final label, so without this
        # we could never report it. None for regression or models with no predict_proba.
        self._eval_proba = eval_proba
        # preprocessing learned during training, reused verbatim at predict time so
        # the two never drift apart (e.g. predict fills blanks with the TRAINING median,
        # not a median recomputed from whatever new rows happen to come in):
        self._impute = impute or {}          # column -> value to fill blanks with
        self._text_cols = text_cols or []    # columns that were one-hot encoded
        self._cat_keep = cat_keep or {}      # high-card columns -> kept categories
        self._date_cols = date_cols or []    # date columns expanded into year/month/...
        # how the model was built (for result.summary() / reproducibility):
        self.n_rows = n_rows
        self.missing = missing
        self.validation = validation
        self.n_folds = n_folds
        self.random_state = random_state
        self.test_size = test_size
        self.baseline = baseline
        self.confidence = confidence
        self.confidence_reason = confidence_reason
        # (col_a, col_b, r) for columns that move together. feature_importance()
        # needs these to say when a ranking is unstable rather than wrong.
        self.correlated_pairs = correlated_pairs or []

    def summary(self) -> None:
        """Print a plain-English recap of how this model was built.

        Handy for your notes and for reproducibility - it lists the target, model,
        data size, how missing values were handled, how it was validated, and the score.
        """
        if self.missing == "drop":
            miss = "rows with blanks were dropped"
        elif self.missing == "fill":
            miss = "blanks filled (median for numbers, most common for text)"
        else:
            miss = str(self.missing)
        if self.validation == "cross":
            val = f"{self.n_folds}-fold cross-validation"
        else:
            pct = f"{self.test_size:.0%}" if self.test_size is not None else "20%"
            val = f"single train/test split (held out {pct})"

        rows = [
            ("Predicting", str(self.target)),
            ("Problem type", "regression (a number)" if self.task == "regression"
                             else "classification (a category)"),
            ("Model", self.model_name),
            ("Rows used", f"{self.n_rows:,}" if self.n_rows is not None else "n/a"),
            ("Input columns", str(len(self.input_columns))),
            ("Missing values", miss),
            ("Validation", val),
            ("Random state", str(self.random_state)),
        ]
        if self.confidence is not None:
            rows.append(("Confidence", f"{self.confidence} ({self.confidence_reason})"))
        if self.task == "regression":
            rows.append(("R2 score", f"{self.score:.3f}" if self.score is not None else "n/a"))
            if self.rmse is not None:
                rows.append(("RMSE", f"{self.rmse:.3f}"))
        else:
            rows.append(("Accuracy", f"{self.score:.1%}" if self.score is not None else "n/a"))
            if self.baseline is not None:
                rows.append(("Baseline", f"{self.baseline:.1%}"))
        _show_scorecard(rows, "guide", title="MODEL SUMMARY")
        return None

    def example_row(self, show: bool = True) -> dict:
        """A ready-to-edit template row: your input columns with sample values filled in.

        By default it PRINTS the template (so you can see every column and its value),
        and also returns it as a dict you can edit and pass to predict:

            new_row = result.example_row()
            new_row['height'] = 5.0      # change any column by name
            kami.predict(result, new_row)

        Pass show=False to get the dict back silently.
        """
        row = dict(self._input_example)
        if show:
            _emit(_wrap(
                f"Kami: Here's your editable row template - {len(row)} column(s), already "
                "filled with example values. Change any value with new_row['column'] = ..., "
                "then run kami.predict(result, new_row).",
            ))
            _emit("")
            if row:
                width = min(max(len(str(k)) for k in row), 28)
                for k, v in row.items():
                    _emit(f"      new_row[{k!r}]{' ' * max(0, width - len(str(k)))} = {v!r}")
            _emit("")
            _emit(_wrap(
                "To see how good this model is overall, run kami.plot_predictions(result); "
                "kami.feature_importance(result) shows which columns it leaned on most.",
                first="      ", indent="      ",
            ))
        return row

    def _predict_help(self) -> str:
        """The friendly 'here's how to pass new data' message."""
        return (
            "Kami needs the new data as a row of named columns (a dict, or a DataFrame), "
            "not loose values.\n"
            "   To predict on one new row, "
            + _predict_example(self.input_columns, self._input_example)
        )

    def _transform_new(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the SAME preprocessing the model was trained with, to new rows.

        Uses the values learned during training (which columns were dropped, what to
        fill blanks with, which columns were one-hot encoded, the final column order),
        so prediction never drifts from training.
        """
        X = df.copy()
        X = X.drop(columns=[c for c in self._id_cols if c in X.columns], errors="ignore")
        if self.target in X.columns:
            X = X.drop(columns=[self.target])
        # expand the same date columns into year/month/day/day-of-week
        if self._date_cols:
            X = _add_date_parts(X, self._date_cols)
        # fill blanks with the values learned at training time (no recomputation here)
        for col in X.columns:
            if not X[col].isna().any():
                continue
            if col in self._impute:
                X[col] = X[col].fillna(self._impute[col])
            elif pd.api.types.is_numeric_dtype(X[col]):
                present = X[col].dropna()
                X[col] = X[col].fillna(present.median() if len(present) else 0)
            else:
                X[col] = X[col].fillna("Missing")
        for col in X.columns:
            if pd.api.types.is_bool_dtype(X[col]):
                X[col] = X[col].astype(int)
        present_text = [c for c in self._text_cols if c in X.columns]
        if present_text:
            X = _apply_cat_grouping(X, self._cat_keep)   # rare/unseen categories -> "Other"
            X = pd.get_dummies(X, columns=present_text, dtype=int)
        return X.reindex(columns=self.feature_columns, fill_value=0)

    def predict(self, new_data, show: bool = True):
        """Predict on new rows. Accepts a dict (one row), a list of dicts, or a DataFrame.

        Kami re-applies the same prep it used during training, so you only pass the
        original input columns - no need to encode or clean anything yourself. The
        prediction is shown in a highlighted block; pass show=False to skip that
        (handy when predicting many rows inside a loop).
        """
        if isinstance(new_data, dict):
            new_data = pd.DataFrame([new_data])
        elif isinstance(new_data, list) and new_data and isinstance(new_data[0], dict):
            new_data = pd.DataFrame(new_data)
        elif not isinstance(new_data, pd.DataFrame):
            raise ValueError(self._predict_help())

        X = self._transform_new(new_data)
        preds = self.raw.predict(X)
        if show:
            proba = None
            if self.task == "classification" and hasattr(self.raw, "predict_proba"):
                try:
                    proba = self.raw.predict_proba(X).max(axis=1)
                except Exception:
                    proba = None
            _show_prediction(self, preds, proba)
        return preds

    def __repr__(self):
        metric = "accuracy" if self.task == "classification" else "R2"
        line = f"<Kami {self.task} model: {self.model_name} | {metric}={self.score:.3f}"
        if self.rmse is not None:
            line += f" | RMSE={self.rmse:.3f}"
        return line + f" | predicting '{self.target}'>"


# --- the functions you actually call ----------------------------------------


# file types kami.load() understands: extension -> (pandas reader, label, package needed, default args)
_READERS = {
    ".csv": ("read_csv", "CSV", None, {}),
    ".txt": ("read_csv", "text", None, {}),
    ".tsv": ("read_csv", "TSV", None, {"sep": "\t"}),
    ".xlsx": ("read_excel", "Excel", "openpyxl", {}),
    ".xls": ("read_excel", "Excel", "xlrd", {}),
    ".json": ("read_json", "JSON", None, {}),
    ".parquet": ("read_parquet", "Parquet", "pyarrow", {}),
    ".feather": ("read_feather", "Feather/Arrow", "pyarrow", {}),
    ".orc": ("read_orc", "ORC", "pyarrow", {}),
    ".h5": ("read_hdf", "HDF5", "tables", {}),
    ".hdf5": ("read_hdf", "HDF5", "tables", {}),
    ".xml": ("read_xml", "XML", "lxml", {}),
}


def load(path: str, **kwargs) -> pd.DataFrame:
    """Load a data file into a DataFrame, picking the right reader from the file name.

    Handles: .csv .tsv .txt .xlsx .xls .json .parquet .feather .orc .h5/.hdf5 .xml
    Any extra keyword arguments pass straight through to the pandas reader, e.g.
        df = kami.load("book.xlsx", sheet_name="Sales")

    If a format needs an extra package you don't have, Kami tells you exactly which
    one to install.
    """
    ext = os.path.splitext(path)[1].lower()

    # formats that aren't flat tables - explain honestly instead of pretending
    if ext == ".sql":
        raise ValueError(
            "A .sql file is a list of database commands, not a table of data, so there's "
            "nothing for Kami to load directly.\n"
            "   To pull data out of SQL you connect to a database and run a query:\n"
            "       import sqlite3, pandas as pd\n"
            "       conn = sqlite3.connect('my_database.db')\n"
            "       df = pd.read_sql('SELECT * FROM my_table', conn)\n"
            "   (A .sql dump first has to be loaded INTO a database, then queried.)"
        )
    if ext in (".nc", ".nc4", ".cdf", ".netcdf"):
        raise ValueError(
            "NetCDF files hold multi-dimensional scientific grids (think climate data: "
            "latitude x longitude x time x value), not flat rows and columns, so they "
            "don't fit Kami's table-shaped world. The 'xarray' library is built for those."
        )

    if ext not in _READERS:
        nice = ", ".join(sorted(_READERS))
        raise ValueError(
            f"Kami doesn't recognise the file type '{ext or '(no extension)'}'.\n"
            f"   It can load: {nice}\n"
            "   If your file really is one of these but named differently, rename it and try again."
        )

    reader_name, label, needs, defaults = _READERS[ext]
    reader = getattr(pd, reader_name, None)
    if reader is None:
        raise ImportError(
            f"Your version of pandas has no {reader_name}() for {label} files. "
            "Updating pandas (pip install -U pandas) should add it."
        )

    try:
        result = reader(path, **{**defaults, **kwargs})
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Kami couldn't find a file at '{path}'. Check the spelling and the folder it's in.\n"
            "   Tip: in a notebook, run  import os; os.getcwd()  to see which folder Kami "
            "is looking in, or pass the full path to the file."
        ) from None
    except ImportError:
        raise ImportError(
            f"Opening {label} files needs the '{needs}' package, which isn't installed yet.\n"
            f"   Install it once:   pip install {needs}\n"
            "   then run this again."
        ) from None

    if isinstance(result, dict):
        sheets = ", ".join(repr(k) for k in list(result)[:5])
        raise ValueError(
            f"That file has several tables/sheets ({sheets} ...). Load one by name, e.g.\n"
            f"   df = kami.load('{os.path.basename(path)}', sheet_name='Sheet1')"
        )

    _emit(
        f"Kami: Loaded {len(result):,} rows x {result.shape[1]} columns from "
        f"'{os.path.basename(path)}' ({label})."
    )
    _emit("      Next step: explore it with   kami.look(df)")
    _emit("      Messy data (quoted numbers, text dates)?  See what it needs:  kami.clean(df)")
    return _use_df(result)


def info() -> None:
    """Print a getting-started guide, organised by what you're trying to do."""
    line = "=" * 64
    rule = "-" * 64
    _emit(line)
    _emit("  KAMI  -  a friendly machine-learning helper for beginners")
    _emit(line)
    _emit("")
    _emit("NEW HERE?  kami.roadmap() walks you through the whole journey.")
    _emit("The short version:")
    _emit("")
    _emit("   df = kami.load('yourfile.csv')        # 1. get your data in")
    _emit("   kami.look(df)                         # 2. explore it")
    _emit("   result = kami.train(df, target='X')   # 3. build a model")
    _emit("   kami.predict(result, new_row)         # 4. predict on new data")
    _emit("")
    _emit("   ('target' just means the column you want to predict.)")
    _emit("")
    _emit(rule)
    _emit("EXPLORE YOUR DATA  -  get to know what you've got")
    _emit("   kami.load('file.csv')      open a file (csv, excel, json, parquet, ...)")
    _emit("   kami.look(df)              column-by-column detail and advice")
    _emit("   kami.eda(df, target='X')   what patterns are in it")
    _emit("   kami.report(df)            a quick high-level summary")
    _emit("   kami.audit(df)             find problems that hurt models (missing, leakage)")
    _emit("   kami.recommend(df)         suggest which column to predict (your target)")
    _emit("")
    _emit(rule)
    _emit("CLEAN YOUR DATA  -  each step is its own function, so you can see what it does")
    _emit("   kami.clean(df)                    what needs fixing (changes nothing)")
    _emit("   df = kami.fix_column_names(df)    'Total Sales ' -> 'total_sales'")
    _emit("   df = kami.fix_missing_tokens(df)  'NA', '?' -> real blanks")
    _emit("   df = kami.fix_spaces(df)          'Texas ' -> 'Texas'")
    _emit("   df = kami.fix_case(df)            'TEXAS', 'Texas' -> 'texas'")
    _emit("   df = kami.fix_types(df)           '$1,234' -> 1234.0, text -> dates")
    _emit("   df = kami.drop_empty(df)          entirely blank rows and columns")
    _emit("   df = kami.drop_duplicates(df)     repeated rows")
    _emit("   kami.check_outliers(df)           extreme values (reports, never deletes)")
    _emit("   df = kami.clean(df, apply=True)   all of the above in one go")
    _emit("")
    _emit(rule)
    _emit("BUILD A MODEL  -  learn the pattern in your data")
    _emit("   result = kami.train(df, target='X')     build a model (safe default picked)")
    _emit("   champ  = kami.bakeoff(df, target='X')   race many models, full metric table")
    _emit("       ...(df, target='X', rank_by='f1')    rank by what YOU care about")
    _emit("   champ.bakeoff_table                     the whole race as plain rows")
    _emit("   kami.models()                           list every model you can choose")
    _emit("   (the options for kami.train are listed further down.)")
    _emit("")
    _emit(rule)
    _emit("UNDERSTAND YOUR MODEL  -  see what it learned, and how good it is")
    _emit("   kami.plot_predictions(result)         how close its predictions land")
    _emit("   kami.feature_importance(result)       which columns it leaned on most")
    _emit("   kami.whatif(result, row, feature='X') how the answer shifts as 'X' changes")
    _emit("   result.summary()                      recap how it was built")
    _emit("")
    _emit(rule)
    _emit("PREDICT & USE IT  -  put the model to work")
    _emit("   new_row = {'col1': value, 'col2': value}   describe one new case")
    _emit("   kami.predict(result, new_row)              predict, with a plain explanation")
    _emit("   result.example_row()                       a ready-to-edit template row")
    _emit("")
    _emit(rule)
    _emit("MAKE CHARTS  -  each explains what you're seeing; add save='name.png' to save")
    _emit("   kami.suggest_charts(df)       not sure which chart? start here")
    _emit("   kami.quickplot(df)            a fast visual overview of everything")
    _emit("   kami.scatter(df, 'a', 'b')    do two numbers move together?")
    _emit("   kami.hist(df, 'a')            how one column's values are spread")
    _emit("   kami.bar(df, 'a')             rows per category (add y='b' for averages)")
    _emit("   kami.line(df, 'a', 'b')       a trend, e.g. over dates")
    _emit("   kami.pie(df, 'a')             each category's share of the whole")
    _emit("   kami.heatmap(df)              how all the numeric columns correlate")
    _emit("   kami.compare({'A': r1, 'B': r2})   several models side by side")
    _emit("")
    _emit(rule)
    _emit("LEARN THE CONCEPTS  -  plain-English help, no jargon")
    _emit("   kami.roadmap()                the whole Kami journey, in order")
    _emit("   kami.learn()                  short lessons on each model")
    _emit("   kami.translate('overfitting') what a data-science word actually means")
    _emit("   kami.models('regression')     the model menu for one kind of problem")
    _emit("")
    _emit(rule)
    _emit("OPTIONS for kami.train(...)")
    _emit("   missing=   blanks: 'fill' (default), 'drop' the rows, or 'ask' to choose")
    _emit("   explain=   chatter: 'guide' (default), 'silent', or 'teacher' (adds the why)")
    _emit("   task=      'regression' / 'classification' to override the auto-detect")
    _emit("   model=     a model name (see kami.models()); default is a strong all-rounder")
    _emit("   ignore=    ['col1', 'col2'] to leave columns out of the model")
    _emit("   validate=  'cross' for 5-fold cross-validation instead of one split")
    _emit("")
    _emit(rule)
    _emit("FILES kami.load() can open  (it picks the reader from the file name):")
    _emit("   .csv .tsv .txt  (always)      .xlsx .xls  (openpyxl)      .json")
    _emit("   .parquet .feather .orc  (pyarrow)    .h5 .hdf5  (tables)    .xml  (lxml)")
    _emit("   If a package is missing, Kami tells you exactly which to install.")
    _emit("")
    _emit(rule)
    _emit("LITTLE EXTRAS:")
    _emit("   kami.set_typing(True)    Kami 'types' its output  (False to stop)")
    _emit("   result.raw               the raw scikit-learn model, for full control")
    _emit(line)


def _plain_dtype(s: pd.Series) -> str:
    """Describe a column's type in plain English."""
    if pd.api.types.is_bool_dtype(s):
        return "true/false"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "dates"
    if pd.api.types.is_integer_dtype(s):
        return "whole numbers"
    if pd.api.types.is_float_dtype(s):
        non_null = s.dropna()
        if len(non_null) and (non_null == non_null.round()).all():
            return "whole numbers"  # whole numbers pandas just stored with a decimal point
        return "decimal numbers"
    if isinstance(s.dtype, pd.CategoricalDtype):
        return "categories"
    return "text"


def _technical_dtype(s: pd.Series) -> str:
    """The name a data scientist would use, beside the plain-English one.

    Kami's job is to get you working today AND to leave you able to hold a
    conversation tomorrow. "whole numbers" is what you need to understand the
    column; "integer" is what everyone else will call it, and what every error
    message, tutorial and job interview will say. Showing both costs one word
    and saves you having to unlearn anything.

    Reports the CONCEPT (integer, float, boolean, string) rather than only the
    pandas dtype, because int64 vs int32 is an implementation detail nobody
    needs on day one - but the real dtype is shown too, since that IS what
    df.dtypes will print back at you.
    """
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_integer_dtype(s):
        return "integer"
    if pd.api.types.is_float_dtype(s):
        # Deliberately still 'float' even when every value happens to be whole.
        # The plain-English label says "whole numbers" because that is what you
        # SEE; the technical label says float because that is what it IS, and
        # the gap between those two is worth noticing early - it is the reason
        # 3.0 == 3 but type(3.0) != type(3).
        return "float"
    if isinstance(s.dtype, pd.CategoricalDtype):
        return "category"
    # Text has two names depending on your pandas. Older versions store it as
    # 'object' - the least intuitive name pandas ships, and one beginners
    # reliably misread as something exotic. Newer versions have a real string
    # dtype. Report whichever is actually true, because that is what
    # df.dtypes will print back at you.
    dt = str(s.dtype).lower()
    if dt == "object":
        return "object (text)"
    if dt in ("str", "string") or dt.startswith("string"):
        return "string"
    return str(s.dtype)


def _example_values(s: pd.Series, k: int = 3) -> str:
    """A short, readable sample of the real values in a column."""
    seen = s.dropna().unique()[:k]
    if pd.api.types.is_datetime64_any_dtype(s):
        out = []
        for v in seen:
            ts = pd.Timestamp(v)
            out.append(ts.strftime("%Y-%m-%d") if ts == ts.normalize()
                       else ts.strftime("%Y-%m-%d %H:%M"))
        return ", ".join(out) if out else "(all blank)"
    out = []
    for v in seen:
        if isinstance(v, (float, np.floating)):
            fv = float(v)
            out.append(str(int(fv)) if fv.is_integer() else f"{fv:.4g}")
        elif isinstance(v, (int, np.integer)):
            out.append(str(int(v)))
        else:
            text = str(v)
            out.append(text[:20] + "..." if len(text) > 20 else text)
    return ", ".join(out) if out else "(all blank)"


def _column_profile(data: pd.DataFrame, max_cols: int = 50) -> list[str]:
    """Build a plain-English, one-line-per-column profile for look()."""
    cols = list(data.columns)
    width = min(max((len(str(c)) for c in cols), default=0), 24)
    n_rows = len(data)
    lines = []
    for col in cols[:max_cols]:
        s = data[col]
        kind = _plain_dtype(s)
        tech = _technical_dtype(s)
        examples = _example_values(s)
        distinct = s.nunique(dropna=True)
        missing = int(s.isna().sum())
        notes = [f"{distinct:,} distinct"]
        if missing:
            notes.append(f"{missing:,} missing")
        if distinct == n_rows and n_rows > 0 and not pd.api.types.is_float_dtype(s):
            notes.append("looks like an ID")
        # Plain English first because that is what makes the column make sense;
        # the real term in brackets because that is what everyone else calls it.
        #
        # The name is TRUNCATED to width, not just padded to it. Padding alone
        # meant one 60-character column name knocked every other row out of
        # alignment - and, once the type name was added, pushed the line past
        # the width budget entirely.
        name = str(col)
        if len(name) > width:
            name = name[:width - 1] + "…"
        prefix = f"      {name:<{width}}  {kind} ({tech}), e.g. "
        suffix = f"   ({', '.join(notes)})"
        # 100 is the line budget, and the floor is small on purpose. A floor of
        # 10 handed out ten characters for examples even when only one was
        # actually free, so a row with a long name and short values (1, 2, 3)
        # sailed past the budget without ever triggering truncation.
        avail = max(6, 100 - len(prefix) - len(suffix))
        if len(examples) > avail:
            examples = examples[:avail - 3].rstrip(", ") + "..."
        lines.append(prefix + examples + suffix)
    if len(cols) > max_cols:
        lines.append(f"      ...and {len(cols) - max_cols} more column(s).")
    return lines


def _show_head(data: pd.DataFrame, n: int = 5) -> None:
    """Show the first n rows: a rich table inside Jupyter, a plain text table elsewhere."""
    head = data.head(n)
    if _in_jupyter():
        try:
            from IPython.display import display
            display(head)
            return
        except Exception:
            pass
    print(head.to_string())


def _show_scorecard(pairs, explain: str, title: str = "TRAINING RESULTS") -> None:
    """Show the key results as their own highlighted block, so they don't get lost.

    `pairs` is a list of (label, value) tuples. In Jupyter this renders as a small
    table; elsewhere it prints inside an ASCII box.
    """
    if _LEVELS.get(explain, 1) < 1:
        return
    if _in_jupyter():
        try:
            from IPython.display import display
            table = pd.DataFrame(
                [v for _, v in pairs],
                index=[k for k, _ in pairs],
                columns=[title.title()],
            )
            display(table)
            return
        except Exception:
            pass
    label_w = max(len(str(k)) for k, _ in pairs)
    rows = [f"{str(k).ljust(label_w)}   {v}" for k, v in pairs]
    inner = max([len(title)] + [len(r) for r in rows])
    bar = "   +" + "-" * (inner + 2) + "+"
    out = [bar, f"   | {title.ljust(inner)} |", bar]
    out += [f"   | {r.ljust(inner)} |" for r in rows]
    out.append(bar)
    _emit("\n".join(out))


def _fmt_num(v) -> str:
    """Format a number nicely for display (commas, no needless decimals)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f == int(f) and abs(f) < 1e15:
        return f"{int(f):,}"
    return f"{f:,.2f}"


def _show_prediction(result, preds, proba=None) -> None:
    """Show the model's prediction as its own highlighted block, with a plain explanation.

    The prediction is the whole point of predicting, so it gets the same standout
    treatment as the training scorecard instead of being a bare value in the output.
    """
    target = result.target
    n = len(preds)

    if n == 1:
        val = preds[0]
        if result.task == "regression":
            _show_scorecard([(f"Predicted {target}", _fmt_num(val))], "guide", title="PREDICTION")
            _emit(_wrap(
                f"Kami: For the row you gave, the model predicts {target} of about "
                f"{_fmt_num(val)}."
            ))
        else:
            pairs = [(f"Predicted {target}", str(val))]
            if proba is not None:
                pairs.append(("Confidence", f"{float(proba[0]):.0%}"))
            _show_scorecard(pairs, "guide", title="PREDICTION")
            conf = (
                f" The model is about {float(proba[0]):.0%} confident in that."
                if proba is not None else ""
            )
            _emit(_wrap(f"Kami: For the row you gave, the model predicts {target} = {val}.{conf}"))
        return

    # several rows -> show them as a table
    table = pd.DataFrame({f"predicted_{target}": preds})
    if proba is not None:
        table["confidence"] = [f"{float(p):.0%}" for p in proba]
    _emit(f"Kami: Predicted {target} for {n:,} rows:")
    shown = table.head(20)
    if _in_jupyter():
        try:
            from IPython.display import display
            display(shown)
            if n > 20:
                _emit(f"   (showing the first 20 of {n:,}; all of them are in your variable)")
            return
        except Exception:
            pass
    _emit(shown.to_string())
    if n > 20:
        _emit(f"   (showing the first 20 of {n:,}; all of them are in your variable)")


def models(task: str = None) -> None:
    """List the models Kami can train, grouped by family, with a one-line note on each.

    Examples:
        kami.models()                  # both regression and classification
        kami.models('regression')      # just the number-predicting models
        kami.models('classification')  # just the category-sorting models

    The one marked [recommended] is a safe, strong place to start.
    """
    if task is None:
        tasks = ["regression", "classification"]
    else:
        t = str(task).strip().lower()
        if t.startswith("reg"):
            tasks = ["regression"]
        elif t.startswith("class") or t.startswith("clf") or t.startswith("cat"):
            tasks = ["classification"]
        else:
            raise ValueError(
                "task must be 'regression' (predicting a number) or 'classification' "
                "(sorting into categories) - or leave it out to see both."
            )
    for t in tasks:
        head = ("REGRESSION models  (for predicting a number)" if t == "regression"
                else "CLASSIFICATION models  (for sorting rows into categories)")
        _emit(head)
        rec = _RECOMMENDED[t]
        for group, names in _MODEL_GROUPS[t].items():
            _emit(f"   {group}:")
            for name in names:
                fam = _LESSON_ALIASES.get(name.lower())
                teaser = _LESSONS[fam]["teaser"] if fam else ""
                mark = "   [recommended]" if name == rec else ""
                _emit(f"     - {name}  ->  {teaser}{mark}")
        _emit("")
    _emit("Use any of them:   result = kami.train(df, target='...', model='NAME')")
    _emit("Curious how one works?   kami.learn('RandomForest')")
    return None


def roadmap() -> None:
    """Show the typical Kami journey, in order - a map from a raw file to predictions.

    Example:  kami.roadmap()
    """
    _emit("THE KAMI ROADMAP - a typical path from raw data to predictions:")
    _emit("")
    # CHECK comes before CLEAN, and cleaning is not "optional".
    #
    # This list used to read LOAD -> CLEAN (optional) -> EXPLORE -> CHECK,
    # which is backwards twice over: you cannot sensibly fix problems you
    # have not looked for yet, and labelling the data-quality step optional
    # is the surest way to guarantee nobody does it. look() now teaches
    # audit-then-clean, and two different orders in one library is worse
    # than either order on its own.
    # Every step answers ONE question, and each is named after the question.
    # This is the same order a working analyst uses, and the same order look()
    # and every function's closing line point along - one path, stated once.
    steps = [
        ("1. LOAD", "What have I got?",
         "df = kami.load('yourfile.csv')",
         "read your file into a table"),
        ("2. LOOK", "What's in it?",
         "kami.look(df)",
         "your columns, their types (plain English AND the real terms), and "
         "what they hold"),
        ("3. EDA", "What patterns are in it?",
         "kami.eda(df, target='...')",
         "which columns move with your answer, which are lopsided, which "
         "barely vary, which are saying the same thing twice"),
        ("4. AUDIT", "Can I trust it?",
         "kami.audit(df, target='...')",
         "duplicates, blanks, leakage, ID columns, dead columns. Reports "
         "only - nothing is changed"),
        ("5. CLEAN", "Fix what the audit found.",
         "kami.clean(df)",
         "lists ONLY the fixes your data actually needs, and names the "
         "command for each. Changes nothing until you run them"),
        ("6. ENGINEER", "Can I build better columns?",
         "kami.engineer(df, target='...')",
         "splits dates apart, computes per-unit rates - and is honest that "
         "the best ideas here come from knowing your subject"),
        ("7. CHOOSE", "Which model should I use?",
         "kami.suggest_model(df, target='...')",
         "three that suit YOUR data, what each costs you, and the line to "
         "run. Trains nothing - you pick"),
        ("8. TRAIN", "Can I predict it?",
         "result = kami.train(df, target='...', model='...')",
         "builds the model you chose. Leave model out and kami picks one, "
         "but it will tell you it did"),
        ("9. EVALUATE", "How good is it?",
         "kami.evaluate(result)",
         "the score next to what it means: your error in real units, and what "
         "you'd get by not modelling at all"),
        ("10. EXPLAIN", "Why did it predict that?",
         "kami.explain(result)",
         "which columns it leaned on, and how far to trust that ranking"),
        ("11. PREDICT", "Use it.",
         "kami.predict(result, new_row)",
         "run the model on brand-new data"),
        ("12. COMPARE", "Could another model do better?",
         "champ = kami.bakeoff(df, target='...')",
         "races several models and keeps the winner"),
    ]
    for label, question, code, why in steps:
        _emit(f"   {label:<14} {question}")
        _emit(f"       {code}")
        _emit(_wrap(f"({why})", first="       ", indent="        "))
        _emit("")

    _emit("   STEP 5 IN DETAIL - cleaning is really eight separate decisions,")
    _emit("   and kami.clean(df) tells you which of them YOUR data needs:")
    _emit("")
    for code, what in [
        ("df = kami.fix_column_names(df)", "'Total Sales ' -> 'total_sales'"),
        ("df = kami.fix_missing_tokens(df)", "'NA', '?', 'unknown' -> real blanks"),
        ("df = kami.fix_spaces(df)", "'Texas ' -> 'Texas'"),
        ("df = kami.fix_case(df, style='lower')", "'TEXAS', 'Texas' -> 'texas'"),
        ("df = kami.fix_types(df)", "'$1,234' -> 1234.0, text -> dates"),
        ("df = kami.drop_empty(df)", "rows/columns that are entirely blank"),
        ("df = kami.drop_duplicates(df)", "repeated rows"),
        ("kami.check_outliers(df)", "extreme values - reports, never deletes"),
    ]:
        _emit(f"       {code:<38} {what}")
    _emit("")
    _emit("   Run them one at a time to see what each does, or all at once")
    _emit("   with  df = kami.clean(df, apply=True).")
    _emit("")
    _emit(_wrap(
        "You can stop anywhere - LOAD + LOOK is useful on its own, and kami "
        "never blocks you from skipping ahead. It will just tell you what "
        "you skipped, because a model built on data you never checked is a "
        "number you cannot defend.",
        first="", indent=""))
    _emit("")
    _emit("Stuck on a word?  kami.translate('overfitting')      "
          "New to the models?  kami.learn()")
    _emit("")
    _emit("Every function takes explain='deep' if you want the reasoning, or")
    _emit("explain='silent' if you want it to stop talking:")
    _emit("       kami.clean(df, explain='deep')")
    _emit("")
    _emit("And every function's arguments are listed by help():")
    _emit("       help(kami.fix_case)      # what style= accepts, and why")
    return None


def look(data=_OMITTED, target: str | None = None,
         task: str | None = None) -> None:
    """Understand a dataset and get advice - without training anything yet.

    If you've already loaded or looked at a dataset, you can skip re-passing it:
    kami.look(target='price') reuses the last dataframe Kami saw.
    """
    data = _resolve_df(data, "kami.look")
    _require_dataframe(data, "kami.look")
    _emit("Kami is looking at your data...")
    _emit("")
    _emit(f"   Shape:   {len(data):,} rows  x  {data.shape[1]} columns")
    _emit("")
    _emit("   A peek at the first 5 rows:")
    _show_head(data, 5)

    _emit("")
    _emit("   What each column holds:")
    for line in _column_profile(data):
        _emit(line)
    _emit(_wrap(
        "   The word in brackets is what a data scientist would call it - "
        "integer, float, boolean, object. Same column, standard name. You'll "
        "meet those words in every tutorial and error message, so kami shows "
        "both rather than making you translate later.",
        first="   ", indent="   "))
    if any(pd.api.types.is_float_dtype(data[c])
           and len(data[c].dropna())
           and (data[c].dropna() == data[c].dropna().round()).all()
           for c in data.columns):
        _emit(_wrap(
            "   Note a column can read as \"whole numbers\" and still be a "
            "float - that just means pandas is storing 3 as 3.0. It behaves "
            "like a decimal, so don't be surprised by a .0 on the end.",
            first="   ", indent="   "))

    missing_per_col = data.isna().sum()
    cols_with_missing = missing_per_col[missing_per_col > 0]
    has_missing = len(cols_with_missing) > 0
    if not has_missing:
        _emit("\n   Missing values: none")
    else:
        total = int(cols_with_missing.sum())
        names = ", ".join(str(c) for c in cols_with_missing.index)
        _emit("")
        _emit(_wrap(f"Missing values: {total:,} total (in: {names}).",
                    first="   ", indent="   "))
        _emit(_wrap(
            'kami.train() fills these for you by default (numbers -> median, text -> "Missing"); '
            "you can drop those rows instead - see the example below once you set a target.",
            first="   ", indent="   ",
        ))

    if target is None:
        example_col = str(data.columns[-1])
        _emit("")
        _emit(_wrap(
            "This is your data-exploration step: look over the columns, their types, and "
            "any missing values above to get a feel for what you've got. When you're ready "
            "to model, tell Kami which column you want to predict.",
            first="   ", indent="   ",
        ))
        _emit("")
        # The order here IS the lesson. Auditing and cleaning used to sit in a
        # "tip" underneath, after training had already been suggested - so
        # everyone went straight from look() to train(), which is exactly the
        # habit this library exists to break. A real workflow checks the data
        # before modelling it, so the numbered path now says so.
        _emit("   Next steps - this is the order a data scientist works in:")
        _emit("     1.  Decide which column you want to predict (this is your 'target').")
        _emit("         Not sure? Run kami.recommend(df) for suggestions.")
        _emit("     2.  See what patterns are in it:")
        _emit(f"             kami.eda(df, target='{example_col}')")
        _emit("         What moves with your answer, what's lopsided, what")
        _emit("         barely varies, what's saying the same thing twice.")
        _emit("     3.  Check whether you can TRUST the data before modelling on it:")
        _emit(f"             kami.audit(df, target='{example_col}')")
        _emit("         Finds duplicates, blanks, dead columns, numbers stored as text,")
        _emit("         stray spaces, mixed capitalisation, leakage. It only reports -")
        _emit("         nothing is changed.")
        _emit("     4.  See what needs fixing:")
        _emit("             kami.clean(df)")
        _emit("         Lists only the fixes YOUR data needs and names the command")
        _emit("         for each one - kami.fix_spaces(df), kami.fix_case(df) and so")
        _emit("         on. It changes nothing, so you run them and watch what each")
        _emit("         does. In a hurry: df = kami.clean(df, apply=True)")
        _emit("     5.  Look again WITH the target, and Kami will recommend a model:")
        _emit(f"             kami.look(df, target='{example_col}')      # <- use your own column name")
        _emit("     6.  Choose a model - three that suit your data, and what each costs:")
        _emit(f"             kami.suggest_model(df, target='{example_col}')")
        _emit("     7.  Then train the one you picked:")
        _emit(f"             result = kami.train(df, target='{example_col}', model='Ridge')")
        _emit("     8.  Judge it, then understand it:")
        _emit("             kami.evaluate(result)     # how good is it?")
        _emit("             kami.explain(result)      # why did it predict that?")
        _emit("")
        _emit(_wrap(
            "The whole path in one line:  kami.roadmap()",
            first="   ", indent="   ",
        ))
        _emit(_wrap(
            "You can skip straight to training and kami will still work - it cleans "
            "what it must in order to train. But it will be guessing at things you "
            "could have decided, and a model built on data you never checked is a "
            "number you cannot defend.",
            first="   ", indent="   ",
        ))
        return

    if target not in data.columns:
        raise ValueError(f"There is no column called '{target}'. "
                         f"Your columns are: {list(data.columns)}")

    y = data[target]
    detected = _detect_task(y, task)
    if detected == "regression":
        plain = "predicting a number on a sliding scale, not sorting rows into groups"
    else:
        plain = "sorting rows into groups/categories, not predicting a number"
    _emit(f"\n   Target: '{target}'  ->  looks like a {detected.upper()} problem")
    _emit(f"      ({plain})")
    if (not pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y)
            and not pd.api.types.is_datetime64_any_dtype(y)
            and _numeric_text_fraction(y) >= _NUMERIC_TEXT_MIN):
        _emit("      Note: these are numbers stored as text - kami.train reads them as "
              "numbers,")
        _emit("      and df = kami.fix_types(df) converts them up front.")

    X = data.drop(columns=[target])
    id_cols = _find_id_like(X)
    text_cols = [c for c in _text_columns(X) if c not in id_cols]
    if id_cols:
        _emit("")
        _emit(_wrap(f"ID-style column(s) Kami would drop (they label rows, they don't "
                    f"help predict): {id_cols}", first="   ", indent="   "))
    if text_cols:
        _emit(_wrap(f"Text column(s) Kami would turn into numbers so the model can use "
                    f"them: {text_cols}", first="   ", indent="   "))
    if detected == "classification":
        _check_imbalance(y.dropna(), "guide")

    # one clear recommendation, with the full catalogue one call away
    recommended = _RECOMMENDED[detected]
    _emit("")
    _emit(_wrap(
        f"Recommended model: {recommended} - a strong, forgiving default that works "
        f"well without any tuning.",
        first="   ", indent="   "))
    _emit(f"   See all {sum(len(v) for v in _MODEL_GROUPS[detected].values())} "
          f"models you could use instead:  kami.models('{detected}')")

    _emit("\n   Next step - check the data before you model on it:")
    _emit(f"      kami.audit(df, target='{target}')   # what's wrong with it? (reports only)")
    _emit( "      kami.clean(df)                     # what needs fixing (reports only)")
    _emit(_wrap(
        "clean() names a separate command for each fix - fix_spaces, fix_case, "
        "fix_types and so on - so you can run them one at a time and see what "
        "each does. It leaves outliers and missing values alone on purpose: "
        "those need you to decide what the data means.",
        first="      ", indent="      "))

    _emit("\n   Then pick a model. This lays out three that suit your data:")
    _emit(f"      kami.suggest_model(df, target='{target}')")
    _emit("\n   ...and train the one you chose:")
    _emit(f"      result = kami.train(df, target='{target}', model='{recommended}')")
    _emit("\n   Leaving model out is fine too - kami picks one and tells you it did:")
    _emit(f"      result = kami.train(df, target='{target}')")
    if has_missing:
        _emit("")
        _emit(_wrap(
            "Your data has blanks. Kami fills them automatically - but if you'd rather "
            "drop the rows with blanks instead, use this line:",
            first="   ", indent="   ",
        ))
        _emit(f"      result = kami.train(df, target='{target}', missing='drop')")


_VERDICT_STARS = {
    "Excellent": 5, "Strong": 4, "Good": 4, "Moderate": 3,
    "Weak": 2, "Very weak": 1, "No signal": 1,
}


def _verdict_stars(verdict: str) -> str:
    """A text star-rating for a verdict, e.g. 'Good' -> '[****-]'."""
    filled = _VERDICT_STARS.get(verdict, 3)
    return "[" + "*" * filled + "-" * (5 - filled) + "]"


def _confidence(n_rows, n_test, spread, missing_frac, imbalance, task):
    """Rate how much to trust the evaluation: 'High'/'Moderate'/'Low' + a plain reason."""
    pts = 0
    worries = []
    if n_rows >= 1000:
        pts += 2
    elif n_rows >= 300:
        pts += 1
    else:
        worries.append(f"only {n_rows} rows of data")
    if spread is not None:                       # cross-validation was used
        pts += 1                                  # sturdier than a single split
        if spread <= 0.07:
            pts += 1
        elif spread > 0.15:
            worries.append("the scores jump around between folds")
    elif n_test is not None:                     # a single holdout split
        if n_test >= 200:
            pts += 2
        elif n_test >= 50:
            pts += 1
        else:
            worries.append(f"only {n_test} rows to test on")
    if missing_frac and missing_frac > 0.3:
        pts -= 1
        worries.append("a large share of values were missing")
    if imbalance is not None and imbalance >= 0.9:
        pts -= 1
        worries.append("the categories are very lopsided")
    level = "High" if pts >= 3 else ("Moderate" if pts >= 1 else "Low")
    if worries:
        reason = "; ".join(worries)
    else:
        good = []
        if n_rows >= 1000:
            good.append("plenty of rows")
        if spread is not None:
            good.append("it held up across several folds")
        elif n_test:
            good.append(f"{n_test} unseen test rows")
        reason = ", ".join(good) if good else "the basic checks look fine"
    return level, reason


def _conc_line(label: str, text: str, width: int = 58) -> None:
    """Print one 'Label:  wrapped text' line inside the conclusion box."""
    head = f"   {label:<13} "
    indent = " " * len(head)
    lines = textwrap.wrap(text, width=width) or [""]
    _emit(head + lines[0])
    for ln in lines[1:]:
        _emit(indent + ln)


def _rmse_example(eval_actual, eval_pred):
    """Pick one typical predicted-vs-actual pair to make RMSE concrete."""
    try:
        a = np.asarray(eval_actual, dtype=float)
        p = np.asarray(eval_pred, dtype=float)
        if len(a) == 0:
            return None
        err = np.abs(a - p)
        i = int(np.argsort(err)[len(err) // 2])   # a middling (typical) miss
        return f"predicted {int(round(p[i]))}, actual {int(round(a[i]))}"
    except Exception:
        return None


def _top_drivers(model, feat_names, k=3):
    """Top-k most influential feature names, if the model exposes that; else []."""
    vals = None
    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        vals = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
    if vals is None or len(vals) == 0:
        return []
    order = np.argsort(vals)[::-1]
    return [str(feat_names[i]) for i in order[:k] if vals[i] > 0]


def _learned_insights(task, target, score, baseline, model, feat_names):
    """A few plain-English takeaways generated from the actual model results."""
    out = []
    if task == "regression":
        has_signal = score > 0.2
    else:
        has_signal = baseline is not None and score > baseline + 0.05

    if has_signal:
        drivers = _top_drivers(model, feat_names, k=2)
        if drivers:
            if len(drivers) == 1:
                out.append(f"'{drivers[0]}' looks most related to '{target}'.")
            else:
                pretty = " and ".join(f"'{d}'" for d in drivers)
                out.append(f"{pretty} look most related to '{target}' "
                           f"(related to, not necessarily the cause).")
        if task == "regression":
            out.append(f"There's real signal here - your columns do help predict '{target}'.")
        else:
            out.append("It beats simply guessing the most common answer, so it found a "
                       "real pattern.")
    else:
        if task == "regression":
            out.append(f"Your columns don't explain '{target}' well - the useful "
                       f"information may not be in this data.")
        else:
            out.append("It doesn't clearly beat just guessing the most common answer yet - "
                       "the useful signal may not be in these columns.")
    return out


def _print_conclusion(task, target, score, rmse, baseline, model, feat_names,
                      eval_actual, eval_pred, conf_level, conf_reason, explain):
    """The plain-English takeaway: what we found, what it means, and what to do next."""
    verdict, _meaning = _interpret_score(task, score, baseline)
    stars = _verdict_stars(verdict)
    bar = "=" * 70

    if task == "regression":
        pct = max(0.0, score) * 100
        if score >= 0.75:
            answer = "Yes - and quite well."
        elif score >= 0.5:
            answer = "Yes - reasonably well."
        elif score >= 0.25:
            answer = "Somewhat."
        elif score > 0.05:
            answer = "Only a little."
        else:
            answer = "Not really - it does no better than guessing the average."
        howgood = (f"R2 = {score:.2f}. In plain terms, the model explains about "
                   f"{pct:.0f}% of why '{target}' changes from one row to the next.")
    else:
        if baseline is not None and score <= baseline + 1e-9:
            answer = (f"Not really - no better than always guessing the most common "
                      f"answer ({baseline:.0%}).")
        elif baseline is not None and score >= baseline + 0.2:
            answer = "Yes - clearly better than guessing."
        else:
            answer = "Somewhat - a little better than guessing."
        howgood = (f"Accuracy = {score:.0%}. On data it had never seen, the model got "
                   f"it right about {score * 100:.0f} times in 100.")

    _emit("")
    _emit("   " + bar)
    _emit("   WHAT KAMI FOUND")
    _emit("   " + bar)
    _conc_line("Question", f"Can '{target}' be predicted from the other columns?")
    _conc_line("Answer", answer)
    _emit("")
    _conc_line("How good", howgood)
    if task == "regression" and rmse is not None:
        ex = _rmse_example(eval_actual, eval_pred)
        tail = f" (e.g. {ex})" if ex else ""
        _conc_line("Typical miss", f"the model is usually off by about {rmse:.0f}{tail}.")
    _conc_line("Verdict", f"{stars} {verdict}")
    _conc_line("Confidence", f"{conf_level} - {conf_reason}.")

    insights = _learned_insights(task, target, score, baseline, model, feat_names)
    if insights:
        _emit("")
        _emit("   What we learned:")
        for line in insights:
            _emit(_wrap(f"- {line}", first="     ", indent="       "))

    nxt = ("kami.feature_importance(result)"
           if _top_drivers(model, feat_names, 1) else "kami.plot_predictions(result)")
    _emit("")
    _conc_line("Do next", nxt)
    _emit("   " + bar)


def _crossval_and_report(model, X, y, task, target, explain, random_state):
    """Run k-fold cross-validation, narrate it, fit a final model on all data.

    Returns (score, rmse, eval_actual, eval_pred) so train() can build the result.
    The score is the average across folds; eval_* are out-of-fold predictions, so
    plot_predictions shows every row predicted by a model that didn't see it.
    """
    n = len(X)
    if task == "classification":
        folds = max(2, min(5, int(y.value_counts().min())))
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    else:
        folds = max(2, min(5, n))
        splitter = KFold(n_splits=folds, shuffle=True, random_state=random_state)

    _say(
        _wrap(
            f"Kami: Using {folds}-fold cross-validation - I split your data into {folds} "
            f"equal parts, then train {folds} times, each time testing on a different part "
            f"and training on the other {folds - 1}. Every row gets tested exactly once."
        ),
        explain, 1,
    )
    _say(
        _wrap(
            "This is more thorough than a single split: you see how stable the score is "
            "across different test sets, not just one that might be lucky or unlucky.",
            first="    ", indent="    ",
        ),
        explain, 2,
    )

    scores = cross_val_score(model, X, y, cv=splitter)
    cv_preds = cross_val_predict(model, X, y, cv=splitter)
    model.fit(X, y)  # final model trained on ALL the data, ready to predict with

    score = float(scores.mean())
    spread = float(scores.std())
    rmse = None
    data_line = f"{n:,} rows, {folds}-fold cross-validation"

    if task == "classification":
        baseline = float(y.value_counts(normalize=True).max())
        verdict, meaning = _interpret_score("classification", score, baseline)
        _show_scorecard(
            [
                ("Model", _model_label(model)),
                ("Problem", "classification (sorting rows into groups)"),
                (f"Average accuracy ({folds} folds)", f"{score:.1%}"),
                ("Spread across folds (+/-)", f"{spread:.1%}"),
                ("Baseline (guess most common)", f"{baseline:.1%}"),
                ("Verdict", verdict),
                ("Data", data_line),
            ],
            explain,
        )
        fold_rows = [(i, float(s), f"{s:.1%}") for i, s in enumerate(scores, 1)]
    else:
        rmse = float(np.sqrt(mean_squared_error(y, cv_preds)))
        baseline = _baseline_rmse(y)
        verdict, meaning = _interpret_score("regression", score)
        _show_scorecard(
            [
                ("Model", _model_label(model)),
                ("Problem", "regression (predicting a number)"),
                (f"Average R2 ({folds} folds)", f"{score:.3f}"),
                ("Spread across folds (+/-)", f"{spread:.3f}"),
                ("RMSE (typical error size)", f"{rmse:.3f}"),
                ("Baseline RMSE (always guess the average)", f"{baseline:.3f}"),
                ("Verdict", verdict),
                ("Data", data_line),
            ],
            explain,
        )
        _explain_baseline(baseline, rmse, explain)
        fold_rows = [(i, float(s), f"{s:.3f}") for i, s in enumerate(scores, 1)]

    # a little ASCII bar chart of the fold scores, so the spread is visible at a glance
    _emit("   SCORE ON EACH FOLD")
    width = 24
    for i, val, label in fold_rows:
        filled = int(round(max(0.0, min(1.0, val)) * width))
        bar = "#" * filled + "-" * (width - filled)
        _emit(f"     Fold {i}  |{bar}|  {label}")
    if spread <= 0.03:
        steady = ("The folds are very close together, so the score is stable and "
                  "trustworthy.")
    elif spread <= 0.08:
        steady = "The folds are fairly close, so the score is reasonably stable."
    else:
        steady = ("The folds vary quite a bit, so treat the average as rough - the score "
                  "depends a lot on which rows are tested.")
    _say(_wrap("   " + steady, first="   ", indent="   "), explain, 1)
    return score, rmse, np.asarray(y), np.asarray(cv_preds), folds, spread


# Why each candidate is worth considering, and what it costs you. Written per
# model rather than per family because "it's a tree model" is not a reason.
_MODEL_CASE = {
    "RandomForestRegressor": (
        "safest first try",
        "Finds curved and stepped patterns on its own, copes with columns on "
        "wildly different scales, and rarely overfits even untuned.",
        "You cannot read WHY it predicted something - only which columns it "
        "leaned on."),
    "RandomForestClassifier": (
        "safest first try",
        "Finds curved and stepped patterns on its own, copes with columns on "
        "wildly different scales, and rarely overfits even untuned.",
        "You cannot read WHY it predicted something - only which columns it "
        "leaned on."),
    "Ridge": (
        "most explainable",
        "Gives you one number per column that you can read straight off: "
        "'each extra bedroom adds 12,400'. kami standardises it first, so "
        "those numbers are comparable to each other.",
        "Assumes the relationship is a straight line. If it isn't, this will "
        "score badly and the coefficients will mislead you."),
    "LogisticRegression": (
        "most explainable",
        "Gives you a readable weight per column and an honest probability "
        "rather than just a label, which matters when you need a confidence "
        "level and not a verdict.",
        "Assumes the classes can be separated by a straight boundary."),
    "GradientBoostingRegressor": (
        "usually the most accurate",
        "Builds trees one after another, each fixing the last one's mistakes. "
        "On tabular data this is what usually wins competitions.",
        "Slower to train, and it WILL overfit a small dataset if you let it."),
    "GradientBoostingClassifier": (
        "usually the most accurate",
        "Builds trees one after another, each correcting the previous one's "
        "errors. Typically the strongest option on tabular data.",
        "Slower to train, and it WILL overfit a small dataset if you let it."),
    "HistGradientBoostingRegressor": (
        "best on large or gappy data",
        "A faster boosting variant that handles missing values natively "
        "instead of needing them filled in first.",
        "Needs a decent number of rows to be worth it; overkill on small "
        "data."),
    "HistGradientBoostingClassifier": (
        "best on large or gappy data",
        "A faster boosting variant that handles missing values natively "
        "instead of needing them filled in first.",
        "Needs a decent number of rows to be worth it; overkill on small "
        "data."),
    "LinearRegression": (
        "simplest possible",
        "The plainest model there is: a straight line through your data. "
        "Worth running as a sanity check - if it does as well as anything "
        "else, your problem is genuinely simple and you should ship this.",
        "kami will refuse to rank its coefficients unless the data is "
        "standardised, because on raw units that ranking is meaningless."),
    "DecisionTreeRegressor": (
        "the one you can actually read",
        "A single tree of yes/no questions. You can print it and follow the "
        "path a prediction took, which no other model here lets you do.",
        "On its own it overfits badly - it is the teaching model, rarely the "
        "shipping one."),
    "DecisionTreeClassifier": (
        "the one you can actually read",
        "A single tree of yes/no questions. You can print it and follow the "
        "exact path any prediction took.",
        "On its own it overfits badly - it is the teaching model, rarely the "
        "shipping one."),
}


def _stars(n: int) -> str:
    return "*" * n + "-" * (5 - n)


def suggest_model(data=_OMITTED, target: str | None = None,
                  task: str | None = None, explain: str = "guide") -> list:
    """Which model should I use? Ranks the candidates that suit YOUR data.

    Trains nothing and picks nothing. It lays out three options with the reason
    each one fits, what each costs you, and the exact line to run - then you
    choose. Returns the model names as a list.

    Example:  kami.suggest_model(df, target='price')
    """
    df = _resolve_df(data, "kami.suggest_model")
    _require_dataframe(df, "kami.suggest_model")
    explain = _check_explain(explain)

    if target is None:
        raise ValueError(
            "kami.suggest_model needs to know what you're predicting.\n"
            "       kami.suggest_model(df, target='price')\n"
            "   Not sure which column? Run kami.recommend(df) first.")
    if target not in df.columns:
        raise ValueError(
            f"'{target}' isn't a column in your data.\n"
            f"   Your columns are: {list(df.columns)}")

    y = df[target]
    task = _detect_task(y, task)
    X = df.drop(columns=[target])
    n_rows = len(df)
    n_num = int(X.select_dtypes(include="number").shape[1])
    n_text = int(X.shape[1] - n_num)
    missing = float(X.isna().to_numpy().mean()) if X.shape[1] else 0.0

    kind = "a number, so this is regression" if task == "regression" \
        else "categories, so this is classification"
    _say("", explain, 1)
    _say(f"   WHICH MODEL?  -  predicting '{target}' ({kind})", explain, 1)
    _say("   " + "=" * 62, explain, 1)
    _say(f"   Your data:  {n_rows:,} rows,  {n_num} number column(s),  "
         f"{n_text} text column(s),  {missing:.0%} missing", explain, 1)
    _say("", explain, 1)

    # Pick three that genuinely suit this dataset, in preference order.
    if task == "regression":
        forest, boost, hist = ("RandomForestRegressor",
                               "GradientBoostingRegressor",
                               "HistGradientBoostingRegressor")
        linear, tree = "Ridge", "DecisionTreeRegressor"
    else:
        forest, boost, hist = ("RandomForestClassifier",
                               "GradientBoostingClassifier",
                               "HistGradientBoostingClassifier")
        linear, tree = "LogisticRegression", "DecisionTreeClassifier"

    picks = [forest, linear]
    if missing > 0.05 and n_rows >= 1000:
        picks.append(hist)
    elif n_rows < 200:
        picks.append(tree)
    else:
        picks.append(boost)

    _say(_wrap("   Three that fit your data. Kami is not choosing for you - "
               "which of these is 'best' depends on whether you need accuracy "
               "or an explanation, and only you know that.",
               first="   ", indent="   "), explain, 1)
    _say("", explain, 1)

    for i, name in enumerate(picks, 1):
        headline, why, cost = _MODEL_CASE.get(
            name, ("worth a try", "A solid general-purpose choice.", ""))
        label = "Ridge" if name == "Ridge" else name
        readable = _bakeoff_interpretability(name)
        _say(f"   {i}. {label:<32}{headline}", explain, 1)
        _say(_wrap(f"      {why}", first="      ", indent="      "), explain, 1)
        if cost:
            _say(_wrap(f"      Costs you:  {cost}",
                       first="      ", indent="                  "), explain, 1)
        _say(f"      Readability:  {_stars(readable)}  ({readable}/5)", explain, 1)
        _say("", explain, 1)
        _say(f"         result = kami.train(df, target='{target}', "
             f"model='{label}')", explain, 1)
        _say("", explain, 1)

    _say("   " + "-" * 62, explain, 1)
    if n_rows < 200:
        _say(_wrap(f"   A note on your {n_rows} rows: that is small. Complex "
                   f"models memorise small datasets rather than learning from "
                   f"them, so the simpler options above are likelier to hold "
                   f"up on data they have not seen.",
                   first="   ", indent="   "), explain, 1)
        _say("", explain, 1)
    if n_text and task:
        _say(_wrap(f"   Your {n_text} text column(s) get converted to numbers "
                   f"automatically before training - kami reports how when it "
                   f"runs.", first="   ", indent="   "), explain, 2)
        _say("", explain, 2)

    _say(_wrap("   Still not sure? Don't guess - measure. This trains every "
               "model and ranks them on your actual data:",
               first="   ", indent="   "), explain, 1)
    _say(f"       kami.bakeoff(df, target='{target}')", explain, 1)
    _say("", explain, 1)
    _say(f"   Every option:  kami.models('{task}')", explain, 1)
    _say("", explain, 1)
    return picks


def train(
    data=_OMITTED,
    target: str = None,
    model=None,
    task: str | None = None,
    explain: str = "guide",
    missing: str = "fill",
    test_size: float = 0.2,
    random_state: int = 42,
    validate: str = "holdout",
    ignore=None,
):
    """Train a model, with the classic beginner mistakes handled and explained for you.

    validate='holdout' (default) checks the model on one held-back test set.
    validate='cross' uses 5-fold cross-validation - more thorough, and it shows you
    how much the score wobbles depending on which rows land in the test set.
    ignore=['col1', 'col2'] leaves those columns out of the model entirely.
    """
    explain = _check_explain(explain)

    data = _resolve_df(data, "kami.train")
    _require_dataframe(data, "kami.train")

    validate = str(validate).lower()
    if validate not in ("holdout", "cross"):
        raise ValueError(
            "validate must be 'holdout' (one test split, the default) or "
            "'cross' (5-fold cross-validation)."
        )

    if target is None:
        raise ValueError(
            "kami.train also needs the name of the column you want to predict.\n\n"
            "   Run it like this (save the result so you can use it after):\n\n"
            "       result = kami.train(df, target='the_column_you_want_to_predict')\n\n"
            "   Not sure which column to predict, or what your columns are called?\n"
            "   Explore first with:  kami.look(df)"
        )

    if target not in data.columns:
        raise ValueError(
            f"There is no column called '{target}'. "
            f"Your columns are: {list(data.columns)}"
        )

    _say("Kami is getting your data ready...", explain, 1)

    # ---- STEP 1: understand what we're working with ----
    _step(1, "Understanding your data", explain)
    y = data[target]
    if (not pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y)
            and not pd.api.types.is_datetime64_any_dtype(y)
            and _numeric_text_fraction(y) >= _NUMERIC_TEXT_MIN):
        example = next((v for v in y.dropna().astype(str) if v.strip()), "")
        y = _coerce_numeric_text(y)
        data = data.copy()
        data[target] = y
        _say(_wrap(f"Kami: Reading '{target}' as a number - it was stored as text "
                   f"(like '{example}'). Tip: df = kami.fix_types(df) does this "
                   f"up front.", first="", indent="      "), explain, 1)
    # a blank (or infinite) target can't be learned from - drop those rows
    if pd.api.types.is_numeric_dtype(y):
        y = y.replace([np.inf, -np.inf], np.nan)
    if y.isna().any():
        keep = y.notna()
        dropped = int((~keep).sum())
        data = data.loc[keep]
        y = y.loc[keep]
        if len(data) == 0:
            raise ValueError(
                f"Every row has a blank '{target}', so there's nothing to learn from. "
                f"Is '{target}' the right column to predict?"
            )
        _say(_wrap(f"Kami: Dropped {dropped:,} row(s) with a blank '{target}' - a model "
                   f"can't learn from rows whose answer is missing.",
                   first="", indent="      "), explain, 1)
    X = data.drop(columns=[target])
    X = X.replace([np.inf, -np.inf], np.nan)        # infinities -> blanks (then filled)
    if ignore:
        ignore = [ignore] if isinstance(ignore, str) else list(ignore)
        drop_now = [c for c in ignore if c in X.columns]
        missing_names = [c for c in ignore if c not in X.columns and c != target]
        if drop_now:
            X = X.drop(columns=drop_now)
            _say(_wrap(f"Kami: Ignoring column(s) {drop_now} as you asked - they won't be "
                       "used to train.", first="", indent="      "), explain, 1)
        if missing_names:
            _say(_wrap(f"Kami: (Couldn't ignore {missing_names} - no such column. "
                       "Carrying on.)", first="", indent="      "), explain, 1)
    detected = _detect_task(y, task)
    # if the user explicitly picked a model, trust what kind of model it is over the guess
    if task is None and isinstance(model, str):
        mt = _model_task(model)
        if mt is not None and mt != detected:
            goal = ("predicting a number" if mt == "regression"
                    else "sorting rows into categories")
            other = "GradientBoostingClassifier" if mt == "regression" else "GradientBoostingRegressor"
            _say(_wrap(
                f"Kami: '{model}' is a {mt} model, so I'll treat this as {goal} "
                f"(not the other way round). If you meant the opposite, pick a model like "
                f"'{other}', or pass task='classification'/'regression'.",
                first="", indent="      "), explain, 1)
            detected = mt
    # a regression target must be numeric; coerce text-numbers, else fail clearly
    if detected == "regression" and not pd.api.types.is_numeric_dtype(y):
        coerced = _coerce_numeric_text(y)
        if float(coerced.notna().mean()) >= 0.5:
            y = coerced.replace([np.inf, -np.inf], np.nan)
            keep = y.notna()
            if not keep.all():
                X, y = X.loc[keep], y.loc[keep]
        else:
            raise ValueError(
                f"'{target}' isn't numeric, so it can't be predicted as a number. "
                f"Use a classification model, or pass task='classification'."
            )
    # for the confidence rating later:
    missing_frac = float(np.asarray(X.isna()).mean()) if X.shape[1] else 0.0
    imbalance = (float(y.value_counts(normalize=True).max())
                 if detected == "classification" else None)
    if detected == "regression":
        plain = "predicting a number, not sorting rows into categories"
    else:
        plain = "sorting rows into categories, not predicting a number"
    _say(
        f"Kami: This looks like a {detected.upper()} problem (target = '{target}').",
        explain,
        1,
    )
    _say(f"    ({plain})", explain, 2)

    # ---- STEP 2: clean and prepare the data ----
    _step(2, "Cleaning and prepping your data", explain)
    id_cols = _find_id_like(X)
    if id_cols and len(id_cols) == X.shape[1]:
        _say(
            "Kami: Every column looks ID-like, so I kept them all - "
            "otherwise there'd be nothing to learn from.",
            explain,
            1,
        )
        id_cols = []
    if id_cols:
        X = X.drop(columns=id_cols)
        _say(
            f"Kami: Dropped ID-style column(s) {id_cols} - they identify rows "
            f"but don't help predict.",
            explain,
            1,
        )
        _say(
            _wrap(
                "If you leave IDs in, the model can 'cheat' by memorising them "
                "instead of learning the real pattern.",
                first="    ", indent="    ",
            ),
            explain,
            2,
        )

    if y.isna().any():
        keep = ~y.isna()
        X, y = X[keep], y[keep]
        _say(
            "Kami: Removed rows with a missing target value "
            "(can't learn from an unknown answer).",
            explain,
            1,
        )

    # Duplicate rows quietly inflate every score kami is about to print.
    #
    # Cross-validation puts a copy of a training row into the test fold, so
    # the model gets graded on something it has already memorised. Unlike most
    # of what kami warns about, this can be worth tenths of an R2.
    #
    # Warned, not dropped. Two houses can genuinely share every listed
    # feature, and silently deleting somebody's rows is a bigger sin than
    # reporting a number with a caveat attached. But the caveat has to be
    # loud, because the score itself looks fine.
    _warn_duplicate_rows(X, y, target, explain)

    # capture the columns the user actually types (the original ones, before we
    # engineer dates or one-hot encode), so predict()'s template matches their data
    input_columns = list(X.columns)
    input_example = {c: _example_scalar(X[c]) for c in input_columns}

    # turn any date columns into numbers the model can learn from
    X, date_cols = _engineer_dates(X, explain)

    X, y, fill_values = _apply_missing_policy(X, y, missing, explain, target)
    # learn the preprocessing now, so predict() can reuse it exactly (no drift):
    #   - impute: what to fill a blank with, per column (the TRAINING median/category)
    #   - text_cols: which columns get one-hot encoded
    impute = {}
    for col in X.columns:
        s = X[col]
        if pd.api.types.is_bool_dtype(s):
            present = s.dropna()
            impute[col] = bool(present.mode().iloc[0]) if len(present) else False
        elif pd.api.types.is_numeric_dtype(s):
            present = s.dropna()
            impute[col] = float(present.median()) if len(present) else 0.0
        else:
            impute[col] = "Missing"
    prep_text_cols = _text_columns(X)

    # Look for entangled columns BEFORE one-hot encoding: dummy columns are
    # correlated by construction and would drown the real finding in noise.
    correlated_pairs = _find_correlated_pairs(X)
    if correlated_pairs:
        worst = correlated_pairs[0]
        _say(
            _wrap(
                f"Kami: '{worst[0]}' and '{worst[1]}' move together almost "
                f"perfectly (r = {worst[2]:.2f})"
                + (f", and {len(correlated_pairs) - 1} other pair(s) are close "
                   f"behind" if len(correlated_pairs) > 1 else "")
                + ". The model can still predict well, but it can't tell which "
                  "of them deserves the credit."
            ),
            explain, 1,
        )
        _say(
            _wrap(
                "This is called multicollinearity. When two columns carry the "
                "same information, the model splits the credit between them "
                "arbitrarily - so a feature-importance ranking can look wrong "
                "even though the predictions are fine. Judge them as a group, "
                "not as a league table.",
                first="    ", indent="    ",
            ),
            explain, 2,
        )

    X, cat_keep = _encode_categoricals(X, explain)

    _check_size(len(X), explain)
    if detected == "classification":
        _check_imbalance(y, explain)

    # ---- STEP 3: choose a model ----
    _step(3, "Choosing a model", explain)
    auto_selected = model is None
    n_text = len(prep_text_cols)
    model = _resolve_model(
        model, detected, random_state, explain, target, missing,
        n_rows=len(X), n_text=n_text, n_numeric=X.shape[1] - n_text,
    )

    # ---- STEP 4: train, then score on data the model has never seen ----
    _step(4, "Training and scoring", explain)

    use_cross = validate == "cross"
    if use_cross and detected == "classification" and int(y.value_counts().min()) < 2:
        _say(
            _wrap(
                "Kami: At least one category has only a single example, which is too few to "
                "cross-validate - falling back to a single train/test split."
            ),
            explain, 1,
        )
        use_cross = False

    if use_cross:
        score, rmse, eval_actual, eval_pred, n_folds, spread = _crossval_and_report(
            model, X, y, detected, target, explain, random_state
        )
        eval_proba = None      # cross-validation reports labels only, not probabilities
        n_test = None
        baseline = (
            float(y.value_counts(normalize=True).max())
            if detected == "classification" else None
        )
    else:
        n_folds = None
        spread = None
        stratify = None
        if detected == "classification" and y.nunique() > 1:
            vc = y.value_counts()
            # only stratify when every class has >=2 members (else the split errors)
            if int(vc.min()) >= 2:
                stratify = y
        baseline = None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify
        )
        _say(
            f"Kami: Held back {test_size:.0%} of your data for testing, so the "
            f"score below is honest.",
            explain,
            1,
        )
        _say(
            _wrap(
                "The model studies only the training part, then I grade it on the "
                "testing part it has never seen. Scoring a model on the same data it "
                "trained on is the #1 beginner mistake - it gives a fake-high score.",
                first="    ", indent="    ",
            ),
            explain,
            2,
        )

        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        n_train, n_test = len(X_train), len(X_test)
        data_line = f"{len(X):,} rows ({n_train:,} train / {n_test:,} test)"
        if n_test < 25:
            _say(
                _wrap(
                    f"Kami: HEADS UP - only {n_test} rows are in the test set, so the score "
                    f"below can swing a lot from run to run. Treat it as rough; for a steadier "
                    f"read use validate='cross' (or get more data if you can)."
                ),
                explain, 1,
            )
        rmse = None
        if detected == "classification":
            score = accuracy_score(y_test, preds)
            baseline = float(y_test.value_counts(normalize=True).max())
            verdict, meaning = _interpret_score("classification", score, baseline)
            _show_scorecard(
                [
                    ("Model", _model_label(model)),
                    ("Problem", "classification (sorting rows into groups)"),
                    ("Accuracy (unseen test data)", f"{score:.1%}"),
                    ("Baseline (guess most common)", f"{baseline:.1%}"),
                    ("Verdict", verdict),
                    ("Data", data_line),
                ],
                explain,
            )
        else:
            score = r2_score(y_test, preds)
            rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
            # Baseline from the TEST rows, not all of them - it has to be the
            # bar the reported score actually cleared.
            baseline = _baseline_rmse(y_test)
            verdict, meaning = _interpret_score("regression", score)
            _show_scorecard(
                [
                    ("Model", _model_label(model)),
                    ("Problem", "regression (predicting a number)"),
                    ("R2 score (unseen test data)", f"{score:.3f}"),
                    ("RMSE (typical error size)", f"{rmse:.3f}"),
                    ("Baseline RMSE (always guess the average)", f"{baseline:.3f}"),
                    ("Verdict", verdict),
                    ("Data", data_line),
                ],
                explain,
            )
            _explain_baseline(baseline, rmse, explain)
        eval_actual = np.asarray(y_test)
        eval_pred = np.asarray(preds)
        # keep the probabilities too, so metrics like ROC AUC can be worked out later
        # from this same held-out split. Not every model offers them, so never assume.
        eval_proba = None
        if detected == "classification" and hasattr(model, "predict_proba"):
            try:
                eval_proba = np.asarray(model.predict_proba(X_test))
            except Exception:
                eval_proba = None

    # the plain-English takeaway: what we found, what it means, how sure to be
    conf_level, conf_reason = _confidence(
        len(X), n_test, spread, missing_frac, imbalance, detected
    )
    if explain != "silent":
        _print_conclusion(
            detected, target, score, rmse, baseline, model, list(X.columns),
            eval_actual, eval_pred, conf_level, conf_reason, explain,
        )

    _say("", explain, 1)
    _say(
        "Model built and ready to use. To predict on new data, "
        + _predict_example(input_columns, input_example)
        + "\n   (result.predict(new_row) works the same; result.raw is the scikit-learn model.)",
        explain,
        1,
    )
    _say(
        _wrap(
            "Heads-up: everything below uses 'result' - that's the variable you saved this "
            "model into. If you ran kami.train(...) without 'result =' in front, run it again "
            "with 'result =' so the lines below work.",
            first="   ", indent="   ",
        ),
        explain, 1,
    )
    alt_model = "Ridge" if detected == "regression" else "LogisticRegression"
    _say("", explain, 1)
    _say("   What you can try next:", explain, 1)
    _say("", explain, 1)
    _say("     UNDERSTAND IT", explain, 1)
    _say("       - How good is it?          kami.plot_predictions(result)", explain, 1)
    _say("       - Which columns mattered?  kami.feature_importance(result)", explain, 1)
    _say("       - Recap how it was built:  result.summary()", explain, 1)
    _say(f"       - How does it work?        kami.learn('{_model_label(model)}')", explain, 1)
    _say("", explain, 1)
    _say("     USE IT", explain, 1)
    _say("       - Predict on new data:     kami.predict(result, new_row)", explain, 1)
    _say(f"       - Try a what-if scenario:  kami.whatif(result, new_row, feature='{input_columns[0]}')",
         explain, 1)
    _say("", explain, 1)
    _say("     IMPROVE IT", explain, 1)
    _say(
        f"       - Try a different model:   result = kami.train(df, target='{target}', model='{alt_model}')",
        explain, 1,
    )
    _say(f"       - See all model options:   kami.models('{detected}')", explain, 1)
    _say(f"       - Auto-try many models:    champ = kami.bakeoff(df, target='{target}')", explain, 1)
    if validate != "cross":
        _say(
            f"       - Check it more rigorously: kami.train(df, target='{target}', validate='cross')",
            explain, 1,
        )

    return KamiResult(
        model=model,
        task=detected,
        model_name=_model_label(model),
        score=score,
        feature_columns=list(X.columns),
        target=target,
        id_cols=id_cols,
        rmse=rmse,
        input_columns=input_columns,
        input_example=input_example,
        fill_values=fill_values,
        eval_actual=eval_actual,
        eval_pred=eval_pred,
        eval_proba=eval_proba,
        impute=impute,
        text_cols=prep_text_cols,
        cat_keep=cat_keep,
        date_cols=date_cols,
        n_rows=len(X),
        missing=missing,
        validation=validate,
        n_folds=n_folds,
        random_state=random_state,
        test_size=test_size,
        baseline=baseline,
        confidence=conf_level,
        confidence_reason=conf_reason,
        correlated_pairs=correlated_pairs,
    )


def predict(result, new_data: pd.DataFrame, show: bool = True):
    """Make predictions with a model from kami.train(), staying in the kami.* family.

        result = kami.train(df, target="price")
        predictions = kami.predict(result, new_rows)   # same as result.predict(new_rows)

    `result.predict(new_rows)` does the identical thing - this is just here so the
    whole flow can read as kami.load -> kami.look -> kami.train -> kami.predict.
    """
    if not isinstance(result, KamiResult):
        raise ValueError(
            "kami.predict() expects the result from kami.train() as its first argument:\n"
            "   result = kami.train(df, target='...')\n"
            "   predictions = kami.predict(result, new_rows)"
        )
    return result.predict(new_data, show=show)


# ======================================================================
# CHARTS  -  simple, plain-language plots built on matplotlib.
#   kami.scatter / kami.bar / kami.line / kami.hist  -> explore your data
#   kami.plot_predictions(result)                    -> see how good a model is
#   kami.compare({...})                              -> compare several models
# Every chart shows inline in Jupyter; pass save='name.png' to also save a file.
# ======================================================================

def _get_plt():
    """Import matplotlib lazily, with a friendly message if it isn't installed."""
    try:
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        raise ImportError(
            "Kami's charts need matplotlib, which isn't installed yet.\n"
            "   Install it once with:   pip install matplotlib\n"
            "   (inside a notebook:     %pip install matplotlib   then restart the kernel)"
        ) from None


def _require_columns(data, cols) -> None:
    """Check that the named columns really exist, with a clear error if not."""
    _require_dataframe(data, "this chart")
    missing = [c for c in cols if c not in data.columns]
    if missing:
        raise ValueError(
            f"These column(s) aren't in your data: {missing}.\n"
            f"   Your columns are: {list(data.columns)}"
        )


def _finish_plot(fig, plt, save) -> None:
    """Save the figure if asked, then show it (inline in Jupyter) and free the memory."""
    if save:
        fig.savefig(save, bbox_inches="tight", dpi=120)
        _emit(f"Kami: Saved chart to '{save}'.")
    plt.show()
    plt.close(fig)


def _chart_note(what: str, yours: str = None) -> None:
    """Print a short 'how to read this chart' note, and an optional data-driven observation."""
    _emit(_wrap("What you're looking at: " + what, first="   ", indent="   "))
    if yours:
        _emit(_wrap("Your data: " + yours, first="   ", indent="   "))


def _corr_phrase(r: float):
    """Plain-English strength + direction for a correlation value."""
    a = abs(r)
    strength = "strong" if a >= 0.6 else ("moderate" if a >= 0.3 else "weak")
    direction = "positive" if r >= 0 else "negative"
    return strength, direction


def scatter(data: pd.DataFrame, x: str, y: str, save: str = None, notes: bool = True) -> None:
    """Scatter plot of two numeric columns - good for spotting a relationship.

    Example:  kami.scatter(df, x='height', y='weight')
    """
    _require_columns(data, [x, y])
    if notes:
        yours = None
        try:
            if pd.api.types.is_numeric_dtype(data[x]) and pd.api.types.is_numeric_dtype(data[y]):
                r = float(data[[x, y]].dropna().corr().iloc[0, 1])
                if pd.notna(r):
                    s, d = _corr_phrase(r)
                    yours = (f"'{x}' and '{y}' show a {s} {d} relationship "
                             f"(correlation {r:+.2f}).")
        except Exception:
            pass
        _chart_note(
            f"each dot is one row, placed by its '{x}' (left-right) and '{y}' (up-down). "
            f"A clear upward or downward drift means they move together; a shapeless cloud "
            f"means little relationship.",
            yours,
        )
    plt = _get_plt()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(data[x], data[y], alpha=0.6, edgecolor="none")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"{y} vs {x}")
    _finish_plot(fig, plt, save)


def line(data: pd.DataFrame, x: str, y: str, save: str = None, notes: bool = True) -> None:
    """Line chart of y against x (sorted by x) - good for trends over time.

    Example:  kami.line(df, x='date', y='sales')
    """
    _require_columns(data, [x, y])
    if notes:
        _chart_note(
            f"'{y}' plotted in order of '{x}' and joined up - good for seeing a trend, or how "
            f"'{y}' changes along '{x}' (often over time)."
        )
    plt = _get_plt()
    ordered = data[[x, y]].dropna().sort_values(x)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(ordered[x], ordered[y], marker="o", markersize=3, linewidth=1.5)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"{y} over {x}")
    fig.autofmt_xdate()
    _finish_plot(fig, plt, save)


def hist(data: pd.DataFrame, column: str, bins: int = 20, save: str = None,
         notes: bool = True) -> None:
    """Histogram of one column - shows how its values are spread out.

    Example:  kami.hist(df, 'attack')
    """
    _require_columns(data, [column])
    if notes:
        yours = None
        s = data[column].dropna()
        if pd.api.types.is_numeric_dtype(data[column]) and len(s):
            yours = (f"'{column}' ranges from {s.min():.0f} to {s.max():.0f}, with most "
                     f"values near {s.median():.0f}.")
        _chart_note(
            f"how often each range of '{column}' shows up - tall bars are common values, and "
            f"the overall spread tells you how varied '{column}' is.",
            yours,
        )
    plt = _get_plt()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(data[column].dropna(), bins=bins, edgecolor="white")
    ax.set_xlabel(f"{column}  (value, split into {bins} bins)")
    ax.set_ylabel("number of rows in that bin")
    ax.set_title(f"Distribution of '{column}'")
    _finish_plot(fig, plt, save)


def bar(data: pd.DataFrame, x: str, y: str = None, save: str = None,
        notes: bool = True) -> None:
    """Bar chart. With only x, shows how many rows fall in each category of x.
    With x and y, shows the average y for each category of x.

    Examples:
        kami.bar(df, x='type')                 # how many of each type
        kami.bar(df, x='type', y='attack')     # average attack per type
    """
    cols = [x] if y is None else [x, y]
    _require_columns(data, cols)
    if notes:
        if y is None:
            vc = data[x].value_counts()
            yours = (f"'{vc.index[0]}' is the most common '{x}' ({int(vc.iloc[0])} rows)."
                     if len(vc) else None)
            what = (f"each bar is how many rows fall in each '{x}' category - taller means "
                    f"more common.")
        else:
            what = (f"each bar is the average '{y}' for each '{x}' category - taller means a "
                    f"higher average.")
            yours = None
        _chart_note(what, yours)
    plt = _get_plt()
    if y is None:
        counts = data[x].value_counts().head(20)
        heights, labels = counts.values, counts.index
        ylab = "number of rows with that value"
        title = f"How many rows in each '{x}'"
    else:
        means = data.groupby(x)[y].mean().sort_values(ascending=False).head(20)
        heights, labels = means.values, means.index
        ylab = f"average '{y}' for that group"
        title = f"Average '{y}' by '{x}'"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([str(v) for v in labels], heights, edgecolor="white")
    ax.set_xlabel(f"{x}  (one bar per category)")
    ax.set_ylabel(ylab)
    ax.set_title(title)
    if len(labels) > 6:
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    _finish_plot(fig, plt, save)


def plot_predictions(result, save: str = None, notes: bool = True) -> None:
    """Show how good a trained model is, on the held-out test rows.

    Regression  -> a 'predicted vs actual' scatter (points near the line = good).
    Classification -> a confusion matrix (big numbers on the diagonal = good).

    Example:  result = kami.train(df, target='price'); kami.plot_predictions(result)
    """
    if not isinstance(result, KamiResult):
        raise ValueError(
            "kami.plot_predictions() expects the result from kami.train():\n"
            "   result = kami.train(df, target='...')\n"
            "   kami.plot_predictions(result)"
        )
    if result._eval_actual is None or result._eval_pred is None:
        raise ValueError("This result has no saved test data to plot. Re-run kami.train(...) first.")

    plt = _get_plt()
    actual, pred, target = result._eval_actual, result._eval_pred, result.target

    if result.task == "regression":
        if notes:
            yours = None
            if result.rmse is not None:
                yours = (f"the closer the dots hug the line, the better. Here they're "
                         f"typically about {result.rmse:.0f} off (R2 = {result.score:.2f}).")
            _chart_note(
                f"each dot is one test row: its real '{target}' (left-right) against the "
                f"model's prediction (up-down). The dashed line is a perfect prediction - "
                f"dots above it are over-estimates, below it are under-estimates.",
                yours,
            )
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(actual, pred, alpha=0.6, edgecolor="none")
        lo = float(min(np.min(actual), np.min(pred)))
        hi = float(max(np.max(actual), np.max(pred)))
        ax.plot([lo, hi], [lo, hi], "--", color="grey", linewidth=1.5,
                label="perfect prediction")
        ax.set_xlabel(f"actual {target}")
        ax.set_ylabel(f"predicted {target}")
        ax.set_title(f"Predicted vs actual {target}  (R2 = {result.score:.3f})")
        ax.legend()
        _finish_plot(fig, plt, save)
        return

    # classification -> confusion matrix
    from sklearn.metrics import confusion_matrix
    if notes:
        _chart_note(
            f"a grid of real answer (rows) against the model's guess (columns). The diagonal "
            f"top-left to bottom-right is where it got things right - bigger numbers there are "
            f"better; anything off the diagonal is a mistake.",
            f"overall it was right {result.score:.0%} of the time on unseen rows.",
        )
    labels = sorted(pd.unique(np.concatenate([actual, pred])).tolist())
    cm = confusion_matrix(actual, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), [str(l) for l in labels], rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), [str(l) for l in labels])
    ax.set_xlabel(f"predicted {target}")
    ax.set_ylabel(f"actual {target}")
    ax.set_title(f"Confusion matrix  (accuracy = {result.score:.1%})")
    thresh = cm.max() / 2 if cm.max() else 0
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _finish_plot(fig, plt, save)


def compare(results, save: str = None) -> None:
    """Compare several trained models on one bar chart, so you can see which did best.

    `results` can be a dict {label: result} or a list of results. They must all be the
    same kind of problem (all regression, or all classification).

    Example:
        a = kami.train(df, target='price', model='RandomForestRegressor')
        b = kami.train(df, target='price', model='Ridge')
        kami.compare({'Random forest': a, 'Ridge': b})
    """
    if isinstance(results, dict):
        items = list(results.items())
    elif isinstance(results, (list, tuple)):
        items = [(r.model_name, r) for r in results]
    else:
        raise ValueError("Pass a dict {label: result} or a list of results from kami.train().")
    if not items:
        raise ValueError("No results to compare - train at least two models first.")
    for _, r in items:
        if not isinstance(r, KamiResult):
            raise ValueError("Every item must be a result from kami.train().")
    tasks = {r.task for _, r in items}
    if len(tasks) > 1:
        raise ValueError(
            "These models aren't comparable: some are regression and some are classification. "
            "Compare like with like."
        )

    task = items[0][1].task
    metric = "R2 (higher is better)" if task == "regression" else "accuracy (higher is better)"
    labels = [str(lbl) for lbl, _ in items]
    scores = [r.score for _, r in items]
    plt = _get_plt()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, scores, edgecolor="white")
    ax.set_ylabel(metric)
    ax.set_title("Model comparison")
    if len(labels) > 6:
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for i, s in enumerate(scores):
        ax.text(i, s, f"{s:.3f}", ha="center", va="bottom")
    _finish_plot(fig, plt, save)


_LESSONS = {
    "linear": {
        "title": "Linear Regression", "teaser": "a straight-line fit for predicting numbers",
        "difficulty": "Beginner",
        "idea": "Picture every house as a dot - size along the bottom, price up the side. "
                "Now lay a single straight ruler through the cloud of dots so it sits as close "
                "to all of them as it can. That ruler is your model: to price a new house, you "
                "read the value off the ruler at its size.",
        "how": "It finds the one straight line (or flat tilt across many columns) that makes "
               "its total miss across all your rows as small as possible. Each column gets a "
               "weight saying how much it pushes the answer up or down.",
        "use_when": ["The relationship is roughly a straight line",
                     "You want a simple model you can explain", "You have only a few columns"],
        "avoid_when": ["The pattern curves or is complex", "There are lots of extreme outliers"],
        "try_it": 'result = kami.train(df, target="price", model="LinearRegression")',
    },
    "ridge": {
        "title": "Ridge Regression", "teaser": "linear regression that resists overfitting",
        "difficulty": "Beginner",
        "idea": "Linear Regression with a seatbelt. Plain linear regression can swing wildly "
                "when two columns say almost the same thing - handing one a huge positive weight "
                "and the other a huge negative one. Ridge gently pulls every weight back toward "
                "zero, so no single column can yank the prediction around.",
        "how": "Same line-fitting as linear regression, but it adds a penalty for large weights, "
               "trading a touch of training accuracy for a steadier, more reliable model.",
        "use_when": ["Your columns overlap or move together", "Plain linear regression overfits"],
        "avoid_when": ["The pattern isn't roughly a straight line"],
        "try_it": 'result = kami.train(df, target="price", model="Ridge")',
    },
    "lasso": {
        "title": "Lasso Regression", "teaser": "linear regression that drops useless columns",
        "difficulty": "Beginner",
        "idea": "Lasso packs light. Give it ten columns when only three matter, and it quietly "
                "sets the other seven weights to exactly zero - dropping them from the model "
                "entirely. You're left with a short, readable shortlist of what actually counts.",
        "how": "Like Ridge, but its penalty can push a weight all the way to zero, so it doubles "
               "as automatic feature selection while it fits the line.",
        "use_when": ["You suspect only a few columns matter", "You want the simplest model possible"],
        "avoid_when": ["Many correlated columns are useful (it may drop one at random)"],
        "try_it": 'result = kami.train(df, target="price", model="Lasso")',
    },
    "logistic": {
        "title": "Logistic Regression", "teaser": "a simple, strong classifier with probabilities",
        "difficulty": "Beginner",
        "idea": "Two crowds on a map - say churners and stayers - and you draw a single straight "
                "fence that best separates them. For a new person, which side do they land on? "
                "Logistic Regression draws that fence and, better still, tells you how sure it is "
                "(90% likely to churn), not just the label.",
        "how": "Despite the name, it's a classifier. It finds a straight boundary between the "
               "groups and outputs a probability for each class.",
        "use_when": ["Sorting rows into two or more categories", "You want probabilities, not just labels",
                     "You need a fast, strong baseline"],
        "avoid_when": ["The groups are tangled and can't be split by a straight line"],
        "try_it": 'result = kami.train(df, target="churn", model="LogisticRegression")',
    },
    "knn": {
        "title": "K-Nearest-Neighbors (KNN)", "teaser": "predicts from the most similar past rows",
        "difficulty": "Beginner",
        "idea": "A new kid moves to town. To guess their favourite music, you look at the five "
                "neighbours living closest and go with the majority. KNN does exactly that: to "
                "predict a new row, it finds the handful of most similar rows it has already seen "
                "and lets them vote (or averages their numbers).",
        "how": "There's no real training step - it just remembers the data. At prediction time it "
               "measures which stored rows are 'nearest' by their column values.",
        "use_when": ["Similar rows tend to have similar answers", "Your dataset isn't huge",
                     "Your columns are on similar scales"],
        "avoid_when": ["Big datasets (it's slow - it compares against everything)",
                       "There are many columns", "Columns are on wildly different scales"],
        "try_it": 'result = kami.train(df, target="price", model="KNeighborsRegressor")',
    },
    "decisiontree": {
        "title": "Decision Tree", "teaser": "a flowchart of yes/no questions",
        "difficulty": "Beginner",
        "idea": "Twenty questions. 'Is the house bigger than 2,000 sq ft?' Yes -> 'Does it have a "
                "garage?' No -> ... Each yes/no answer sends you down a branch until you reach a "
                "guess at the bottom. A Decision Tree builds that flowchart automatically, always "
                "asking the question that best splits the answers.",
        "how": "It repeatedly splits the data on the single question that most cleanly separates "
               "the target, growing a tree of yes/no rules.",
        "use_when": ["You want a model you can read and explain", "You have mixed numbers and categories",
                     "The pattern is non-linear"],
        "avoid_when": ["You need top accuracy - a single tree overfits (use a forest instead)"],
        "try_it": 'result = kami.train(df, target="price", model="DecisionTreeRegressor")',
    },
    "randomforest": {
        "title": "Random Forest", "teaser": "a voting crowd of trees (Kami's default)",
        "difficulty": "Beginner", "tag": "Kami's default model",
        "idea": "Ask one person to guess and they might be biased. Ask a hundred different people "
                "and average their guesses, and the errors tend to cancel out. A Random Forest "
                "grows hundreds of decision trees, each on a random slice of your rows and "
                "columns, then averages their votes. The crowd beats the individual.",
        "how": "Many trees, each trained on a random subsample, combined by voting or averaging - "
               "which cancels out any single tree's mistakes and rarely overfits.",
        "use_when": ["Almost any table", "Mixed data and missing values",
                     "You want strong results with no tuning"],
        "avoid_when": ["You need maximum speed", "You need a model you can read as one simple rule"],
        "try_it": 'result = kami.train(df, target="price", model="RandomForestRegressor")',
    },
    "gradientboosting": {
        "title": "Gradient Boosting", "teaser": "trees that fix each other's mistakes",
        "difficulty": "Intermediate",
        "idea": "Write a rough first draft, then revise - each pass fixing the worst mistakes "
                "left over. Gradient Boosting builds trees one at a time, and every new tree "
                "focuses on the rows the model is still getting wrong. Slowly, the team of trees "
                "sands down the errors.",
        "how": "Trees are added in sequence, each correcting the leftover errors of the ones "
               "before it. Often the most accurate model on tables - but more sensitive to its "
               "settings.",
        "use_when": ["You want top accuracy and will tune a little", "The pattern is non-linear"],
        "avoid_when": ["You want a quick, no-fuss model", "You can't watch carefully for overfitting"],
        "try_it": 'result = kami.train(df, target="price", model="GradientBoostingRegressor")',
    },
    "naivebayes": {
        "title": "Naive Bayes", "teaser": "a fast probability-based classifier",
        "difficulty": "Beginner",
        "idea": "Guess the fruit from clues. Round? Orange-coloured? Tennis-ball sized? Each clue "
                "nudges your guess toward 'orange'. Naive Bayes weighs each column's clue "
                "separately and multiplies them together, 'naively' assuming the clues don't "
                "depend on one another.",
        "how": "It uses probability (Bayes' rule) and treats each column as independent evidence - "
               "which makes it extremely fast, even with many columns.",
        "use_when": ["You want a quick baseline", "There are lots of columns, or text/word counts",
                     "You have little data"],
        "avoid_when": ["Columns are strongly related (the independence assumption breaks)",
                       "You need well-calibrated probabilities"],
        "try_it": 'result = kami.train(df, target="churn", model="GaussianNB")',
    },
    "svm": {
        "title": "Support Vector Machine (SVM)", "teaser": "finds the widest gap between groups",
        "difficulty": "Intermediate",
        "idea": "Two neighbourhoods, and you want the widest possible empty street between them - "
                "not a fence crammed against the nearest houses, but the boundary with the most "
                "breathing room on both sides. An SVM finds that maximum-margin boundary, and can "
                "curve it to handle trickier shapes.",
        "how": "It places the boundary with the largest gap to the nearest points of each group, "
               "and can bend that boundary for non-linear patterns.",
        "use_when": ["Smaller, scaled datasets", "Many columns", "Complex but clean boundaries"],
        "avoid_when": ["Large datasets (slow)", "You want easy interpretation or feature importance"],
        "try_it": 'result = kami.train(df, target="churn", model="SVC")',
    },
    "neuralnet": {
        "title": "Neural Network (MLP)", "teaser": "flexible layers for very complex patterns",
        "difficulty": "Advanced",
        "idea": "A relay team of tiny decision-makers. Your data passes through layer after layer "
                "of simple units, each one reshaping the signal a little before handing it on. "
                "Stack enough layers and the network can learn remarkably twisty patterns - but "
                "it needs lots of examples and patience.",
        "how": "Layers of weighted connections that adjust themselves during training to fit "
               "complex relationships. Powerful, but data-hungry and hard to interpret.",
        "use_when": ["You have lots of data and complex patterns", "You can afford to tune it"],
        "avoid_when": ["Small tables (it overfits)", "You need speed", "You need to explain the model"],
        "try_it": 'result = kami.train(df, target="price", model="MLPRegressor")',
    },
    "tabpfn": {
        "title": "TabPFN & foundation models",
        "teaser": "pre-trained: it reads your table without training on it",
        "difficulty": "Advanced", "tag": "not built into kami - explainer",
        "idea": "Every other model here starts from nothing. It stares at your rows, finds a "
                "pattern, and that knowledge dies with your dataset. TabPFN shows up already "
                "experienced: it was pre-trained on millions of synthetic tables, so it "
                "recognises the shape of your problem the way a veteran doctor recognises a "
                "symptom pattern - no study period. You hand it your data and it just answers, "
                "with no fitting step at all.",
        "how": "It's a 'Prior-data Fitted Network' - a transformer trained once, on millions of "
               "generated datasets, to do prediction itself. Your rows go in as context and the "
               "answers come out in a single pass (in-context learning), the way a language "
               "model answers from a prompt. TabPFN v2 landed in Nature in early 2025; v2.5 "
               "handles roughly 100,000 rows and 2,000 columns. On small-to-medium benchmarks "
               "these models now regularly beat gradient-boosted trees - the first time anything "
               "has seriously challenged boosting on tables. TabICL and Google's TabFM are "
               "chasing the same idea.",
        "use_when": ["You have a small or medium table and want state-of-the-art accuracy",
                     "You have very little data (this is where it shines brightest)",
                     "You want a strong answer without tuning anything"],
        "avoid_when": ["Very large tables - gradient boosting is still the practical champion at scale",
                       "You need to explain WHY it predicted something",
                       "You can't add heavy dependencies (it needs PyTorch and downloaded weights)",
                       "You're on a slow machine with no GPU"],
        "try_it": 'champ = kami.bakeoff(df, target="...")   # get an honest baseline first',
        "explainer": True,
        "note": "Kami doesn't ship TabPFN, on purpose: it needs PyTorch and downloaded model "
                "weights, which would make installing kami far heavier for everyone. To try it "
                "yourself, `pip install tabpfn` - it copies scikit-learn's .fit()/.predict() "
                "style, so what you've learned here carries straight over. Race it against "
                "kami.bakeoff()'s winner and see if it really wins on YOUR data.",
    },
}

_LESSON_ORDER = ["linear", "ridge", "lasso", "logistic", "knn", "decisiontree",
                 "randomforest", "gradientboosting", "naivebayes", "svm", "neuralnet",
                 "tabpfn"]

_LESSON_ALIASES = {
    "linearregression": "linear", "linear": "linear", "ols": "linear",
    "ridge": "ridge", "ridgeregression": "ridge",
    "lasso": "lasso", "lassoregression": "lasso",
    "logisticregression": "logistic", "logistic": "logistic", "logreg": "logistic",
    "kneighbors": "knn", "kneighborsregressor": "knn", "kneighborsclassifier": "knn",
    "knn": "knn", "nearestneighbors": "knn", "knearestneighbors": "knn",
    "decisiontree": "decisiontree", "decisiontreeregressor": "decisiontree",
    "decisiontreeclassifier": "decisiontree", "tree": "decisiontree",
    "randomforest": "randomforest", "randomforestregressor": "randomforest",
    "randomforestclassifier": "randomforest", "forest": "randomforest", "rf": "randomforest",
    "gradientboosting": "gradientboosting", "gradientboostingregressor": "gradientboosting",
    "gradientboostingclassifier": "gradientboosting", "boosting": "gradientboosting", "gbm": "gradientboosting",
    "histgradientboosting": "gradientboosting", "histgradientboostingregressor": "gradientboosting",
    "histgradientboostingclassifier": "gradientboosting", "histboosting": "gradientboosting",
    "tabpfn": "tabpfn", "tabularfoundationmodel": "tabpfn", "foundationmodel": "tabpfn",
    "tabfm": "tabpfn", "tabicl": "tabpfn", "priordatafittednetwork": "tabpfn", "pfn": "tabpfn",
    "gaussiannb": "naivebayes", "naivebayes": "naivebayes", "nb": "naivebayes", "bayes": "naivebayes",
    "svr": "svm", "svc": "svm", "svm": "svm", "supportvector": "svm", "supportvectormachine": "svm",
    "mlpregressor": "neuralnet", "mlpclassifier": "neuralnet", "mlp": "neuralnet",
    "neuralnetwork": "neuralnet", "neuralnet": "neuralnet", "nn": "neuralnet",
}


def _print_lesson(fam: str) -> None:
    L = _LESSONS[fam]
    bar = "=" * 70
    _emit(bar)
    _emit(f"KAMI ACADEMY  -  {L['title'].upper()}")
    _emit(bar)
    tag = f"   ({L['tag']})" if L.get("tag") else ""
    _emit(f"Difficulty:   {L['difficulty']}{tag}")
    _emit("")
    _emit("THE IDEA")
    _emit(_wrap(L["idea"], first="   ", indent="   "))
    _emit("")
    _emit("HOW IT WORKS")
    _emit(_wrap(L["how"], first="   ", indent="   "))
    _emit("")
    _emit("GOOD FIT WHEN")
    for s in L["use_when"]:
        _emit(_wrap(f"+ {s}", first="   ", indent="     "))
    _emit("")
    _emit("MAYBE NOT WHEN")
    for s in L["avoid_when"]:
        _emit(_wrap(f"- {s}", first="   ", indent="     "))
    if L.get("note"):
        _emit("")
        _emit("WORTH KNOWING")
        _emit(_wrap(L["note"], first="   ", indent="   "))
    _emit("")
    # some lessons explain a model kami doesn't ship, so "TRY IT" would mislead
    _emit("WHERE TO START" if L.get("explainer") else "TRY IT")
    _emit(f"   {L['try_it']}")
    _emit(bar)


def learn(model_name: str = None) -> None:
    """Kami Academy: plain-English, story-first lessons on the models Kami offers.

    Each lesson opens with a vivid picture of how the model thinks, then covers how
    it really works, when it's a good fit, when to avoid it, and a line to try it.
    Call with no name to see the full list.

    Example:  kami.learn('RandomForest')   or   kami.learn()
    """
    if model_name is None or str(model_name).strip() == "":
        _emit("KAMI ACADEMY - call kami.learn('name') for a lesson on any of these:")
        _emit("")
        for fam in _LESSON_ORDER:
            _emit(f"   {_LESSONS[fam]['title']:<28} {_LESSONS[fam]['teaser']}")
        _emit("")
        _emit("Example:  kami.learn('RandomForest')")
        _emit("Confused by a word?  kami.translate('overfitting')")
        return None
    key = str(model_name).strip().lower().replace(" ", "").replace("_", "").replace("-", "")
    fam = _LESSON_ALIASES.get(key)
    if fam is None:
        titles = [_LESSONS[f]["title"] for f in _LESSON_ORDER]
        raise ValueError(
            f"I don't have a lesson for '{model_name}'.\n"
            f"   Try one of: {titles}\n"
            f"   Or run kami.learn() with no name to see the list."
        )
    _print_lesson(fam)
    return None


# ======================================================================
# PLAIN-ENGLISH DICTIONARY  -  kami.translate('term')
# ======================================================================

_GLOSSARY = {
    "overfitting": {
        "term": "Overfitting",
        "plain": "The model memorised the training data instead of learning the general "
                 "pattern - so it looks great on data it has seen, but does poorly on new data.",
        "why": "It gives false confidence: it will likely disappoint on the data you actually "
               "care about. Cross-validation helps you catch it.",
    },
    "underfitting": {
        "term": "Underfitting",
        "plain": "The model is too simple to capture the pattern, so it does poorly even on the "
                 "training data.",
        "why": "Usually a sign to try a more flexible model (like a random forest) or add "
               "better columns.",
    },
    "feature": {
        "term": "Feature",
        "plain": "Just another word for an input column - one piece of information the model "
                 "uses to make its prediction.",
    },
    "target": {
        "term": "Target",
        "plain": "The column you're trying to predict - the answer the model learns to produce.",
    },
    "regression": {
        "term": "Regression",
        "plain": "Predicting a number, like price, age, or temperature.",
    },
    "classification": {
        "term": "Classification",
        "plain": "Sorting each row into a category, like spam vs not-spam, or which species.",
    },
    "r squared": {
        "term": "R-squared (R2)",
        "plain": "A regression score, usually 0 to 1: roughly the share of the target's "
                 "variation the model explains. 0.8 means it explains about 80%.",
        "why": "Higher is better. 1.0 is perfect; 0 or below means no better than guessing the "
               "average every time.",
    },
    "rmse": {
        "term": "RMSE (root mean squared error)",
        "plain": "The typical size of the model's mistake, in the same units as the target. "
                 "RMSE of 19 means it's usually off by about 19.",
        "why": "Lower is better, and it's in your target's units - so it's easy to feel whether "
               "that error is acceptable.",
    },
    "mae": {
        "term": "MAE (mean absolute error)",
        "plain": "The average size of the model's mistakes, in the target's units. Like RMSE, "
                 "but less swayed by the occasional huge miss.",
    },
    "baseline": {
        "term": "Baseline",
        "plain": "The score you'd get from a trivial guess - the average (for numbers) or the "
                 "most common answer (for categories). Your model should beat it.",
        "why": "If a model can't beat the baseline, it hasn't learned anything useful.",
    },
    "cross validation": {
        "term": "Cross-validation",
        "plain": "Testing the model on several different splits of the data and averaging the "
                 "scores, instead of trusting one lucky or unlucky split.",
        "why": "It gives a more trustworthy estimate of how the model will do on new data.",
    },
    "train test split": {
        "term": "Train/test split",
        "plain": "Holding back part of your data to test on, so the model is graded on rows it "
                 "never saw while training.",
        "why": "Testing on data the model already learned from would give a falsely high score.",
    },
    "leakage": {
        "term": "Data leakage",
        "plain": "When a column secretly carries information about the answer that you wouldn't "
                 "really have at prediction time - so the model 'cheats'.",
        "why": "It makes scores look amazing in testing but useless in the real world. Watch for "
               "columns worked out from the target.",
    },
    "one hot encoding": {
        "term": "One-hot encoding",
        "plain": "Turning a text column into numbers by making a separate 0/1 column for each "
                 "category (e.g. colour -> colour_red, colour_blue).",
        "why": "Models do maths, not words, so categories must become numbers first. Kami does "
               "this for you.",
    },
    "accuracy": {
        "term": "Accuracy",
        "plain": "For classification: the share of predictions the model got right (77% means "
                 "77 of every 100).",
        "why": "Easy to read, but can mislead when one category is much more common - always "
               "check it against the baseline.",
    },
    "precision": {
        "term": "Precision",
        "plain": "Of the rows the model labelled positive, how many really were. High precision "
                 "means few false alarms.",
    },
    "recall": {
        "term": "Recall",
        "plain": "Of the rows that really were positive, how many the model caught. High recall "
                 "means few misses.",
    },
    "bias": {
        "term": "Bias (high bias)",
        "plain": "A model that's too simple and misses the real pattern - closely related to "
                 "underfitting.",
    },
    "variance": {
        "term": "Variance (high variance)",
        "plain": "A model that's too sensitive to the exact training rows and changes a lot when "
                 "the data changes - closely related to overfitting.",
    },
    "hyperparameter": {
        "term": "Hyperparameter",
        "plain": "A setting you choose before training (like how many trees in a forest), as "
                 "opposed to something the model learns from the data itself.",
    },
    "outlier": {
        "term": "Outlier",
        "plain": "A row with an unusually extreme value, far from the rest. It can pull some "
                 "models off course.",
    },
    "imbalance": {
        "term": "Class imbalance",
        "plain": "When one category vastly outnumbers the others (say 95% 'no', 5% 'yes').",
        "why": "It can make accuracy look high while the model quietly ignores the rare class - "
               "the one you often care about most.",
    },
    "scaling": {
        "term": "Scaling (normalisation)",
        "plain": "Putting numeric columns on a similar range so no single column dominates just "
                 "because its numbers are bigger.",
        "why": "It matters a lot for distance-based models like KNN and SVM.",
    },
    "ensemble": {
        "term": "Ensemble",
        "plain": "Combining many models into one (like a forest of trees) so their individual "
                 "mistakes cancel out.",
        "why": "Usually more accurate and steadier than any single model.",
    },
    "feature importance": {
        "term": "Feature importance",
        "plain": "A ranking of which columns influenced the model's predictions the most.",
        "why": "It hints at what's driving the target - but read it as 'related to', not proven "
               "cause.",
    },
}

_GLOSSARY_ORDER = [
    "target", "feature", "regression", "classification", "r squared", "rmse", "mae",
    "accuracy", "precision", "recall", "baseline", "overfitting", "underfitting",
    "bias", "variance", "cross validation", "train test split", "leakage",
    "one hot encoding", "imbalance", "scaling", "hyperparameter", "outlier",
    "ensemble", "feature importance",
]

_GLOSSARY_ALIASES = {
    "r2": "r squared", "rsquared": "r squared", "r 2": "r squared",
    "root mean squared error": "rmse",
    "mean absolute error": "mae",
    "data leakage": "leakage", "target leakage": "leakage",
    "onehot": "one hot encoding", "one hot": "one hot encoding", "onehotencoding": "one hot encoding",
    "normalization": "scaling", "normalisation": "scaling", "normalize": "scaling", "standardization": "scaling",
    "class imbalance": "imbalance", "imbalanced": "imbalance",
    "high bias": "bias", "high variance": "variance",
    "cv": "cross validation", "k fold": "cross validation", "kfold": "cross validation",
    "holdout": "train test split", "train/test split": "train test split",
    "params": "hyperparameter", "parameter": "hyperparameter", "hyperparameters": "hyperparameter",
    "outliers": "outlier", "features": "feature",
}


def translate(term: str = None) -> None:
    """Plain-English translations of data-science jargon.

    Call with no word to see the list, or pass a term:  kami.translate('overfitting')
    """
    if term is None or str(term).strip() == "":
        _emit("Plain-English translations - call kami.translate('word'):")
        _emit("")
        line, row = "   ", []
        for key in _GLOSSARY_ORDER:
            row.append(_GLOSSARY[key]["term"])
        for t in row:
            _emit(f"   - {t}")
        _emit("")
        _emit("Example:  kami.translate('overfitting')")
        return None
    norm = " ".join(str(term).strip().lower().replace("-", " ").replace("_", " ").split())
    key = norm if norm in _GLOSSARY else _GLOSSARY_ALIASES.get(norm)
    entry = _GLOSSARY.get(key) if key else None
    if entry is None:
        known = [_GLOSSARY[k]["term"] for k in _GLOSSARY_ORDER]
        raise ValueError(
            f"I don't have a translation for '{term}' yet.\n"
            f"   I know: {known}\n"
            f"   Or run kami.translate() with no word to see the list."
        )
    _emit(f"'{entry['term']}' in plain English:")
    _emit(_wrap(entry["plain"], first="   ", indent="   "))
    if entry.get("why"):
        _emit("")
        _emit("Why it matters:")
        _emit(_wrap(entry["why"], first="   ", indent="   "))
    return None


def feature_importance(result, top: int = 15, save: str = None, chart: bool = True) -> None:
    """Show which columns the model leaned on most, ranked from strongest down.

    Prints a plain-English ranking (strong / moderate / minor influence) and,
    unless chart=False, draws a bar chart too.

    WHAT IT MEASURES depends on the model, because one method does not fit all:

      Tree models (RandomForest, GradientBoosting, DecisionTree)
          share of the model's decisions each column drives. Strength only,
          no direction. Note this measure favours columns with many distinct
          values, so an ID or timestamp can rank high for the wrong reason.

      Scaled linear models (Ridge, Lasso, LogisticRegression)
          standardized coefficients - the effect of moving that column by one
          standard deviation. Comparable across columns, and signed, so you
          get direction too.

      Plain LinearRegression
          REFUSED. Its coefficients are in each column's own units, so one may
          be 'per dollar' and the next 'per year'. Ranking those against each
          other measures your choice of units, not importance. Use Ridge (kami
          standardizes it for you) or a tree model instead.

      KNN, SVR
          no importances of any kind - the model never forms a per-column
          weight. Re-train with a tree model.

    Example:  result = kami.train(df, target='price'); kami.feature_importance(result)
    """
    if not isinstance(result, KamiResult):
        raise ValueError("kami.feature_importance() expects the result from kami.train().")
    # See through a scaling Pipeline to the estimator that actually holds the
    # coefficients. Ridge, Lasso and LogisticRegression are wrapped now, and a
    # Pipeline has no .coef_ of its own.
    model, was_scaled = _unwrap_estimator(result.raw)

    names = list(result.feature_columns)
    signed = None
    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
        kind = "importance (share of the decisions)"
        mode = "tree"
    elif hasattr(model, "coef_"):
        # A coefficient's SIZE depends on its column's units. On unscaled
        # data, one on square_feet (values ~2000) and one on bedrooms
        # (values ~3) are per-square-foot and per-bedroom - different
        # quantities, and ranking them against each other is meaningless.
        #
        # When the model sat behind a StandardScaler every column was in
        # standard deviations, so the coefficients ARE comparable. When it
        # didn't, kami refuses to rank rather than printing a ranking with a
        # disclaimer under it - the ranking is the claim, and a caveat
        # doesn't unmake it.
        if not was_scaled:
            raise ValueError(
                f"{result.model_name} was fitted on your columns in their original "
                f"units, so its coefficients can't be ranked against each other - "
                f"one might be 'per dollar' and the next 'per year'. A bigger number "
                f"would just mean smaller units, not a stronger effect.\n\n"
                f"  To see what actually matters, re-train with either:\n"
                f"      model='Ridge'                  (kami scales it for you)\n"
                f"      model='RandomForest{'Regressor' if result.task == 'regression' else 'Classifier'}'  "
                f"(measures importance directly)"
            )
        coef = np.asarray(model.coef_, dtype=float)
        if coef.ndim == 1:
            signed = coef
        elif coef.shape[0] == 1:
            signed = coef[0]
        vals = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
        kind = "standardized coefficient (effect per 1 standard deviation)"
        mode = "linear"
    else:
        fallback = "RandomForestRegressor" if result.task == "regression" else "RandomForestClassifier"
        raise ValueError(
            f"{result.model_name} doesn't expose feature importances. To see which "
            f"columns matter, re-train with a tree-based model, e.g. model='{fallback}'."
        )

    # --- plain-English ranking (no chart needed) ---
    mx = float(vals.max()) or 1.0
    total = float(vals.sum()) or 1.0

    def _label(rel):
        if rel >= 0.66:
            return "strong"
        if rel >= 0.33:
            return "moderate"
        return "minor"

    order = np.argsort(vals)[::-1][:top]
    pairs = []
    for rank, i in enumerate(order, 1):
        lab = _label(vals[i] / mx)
        if mode == "tree":
            value_str = f"{lab} influence ({vals[i] / total:.0%})"
        elif signed is not None:
            value_str = f"{lab} influence ({'+' if signed[i] >= 0 else '-'})"
        else:
            value_str = f"{lab} influence"
        pairs.append((f"{rank}. {names[i]}", value_str))
    _chart_note(
        f"a ranking of which columns the model leaned on most when predicting "
        f"'{result.target}', strongest first. Read it as 'related to', not proven cause - a "
        f"column can rank high because it moves alongside the real driver."
    )
    _show_scorecard(pairs, "guide",
                    title=f"WHICH COLUMNS MATTER MOST (for '{result.target}')")
    top_name = names[int(np.argmax(vals))]
    _emit(_wrap(f"Kami: '{top_name}' is most associated with '{result.target}'."))

    # If the columns at the top move together, the ORDER between them is
    # arbitrary. Saying so is the difference between a reader trusting a
    # ranking that happens to be unstable and understanding what they're
    # looking at. This is the commonest reason importance "looks wrong".
    shown = {str(names[i]) for i in order}
    entangled = [p for p in getattr(result, "correlated_pairs", [])
                 if str(p[0]) in shown and str(p[1]) in shown]
    if entangled:
        a, b, r = entangled[0]
        _emit("")
        _emit(_wrap(
            f"    CAREFUL - this ranking hides things. '{a}' and '{b}' move "
            f"together (r = {r:.2f})"
            + (f", as do {len(entangled) - 1} other pair(s) in this list"
               if len(entangled) > 1 else "")
            + ".",
            first="    ", indent="    "))

        if mode == "tree":
            # Trees do NOT share credit between correlated columns - at every
            # split they take the single best one, so the runner-up gets
            # nothing at all. A column showing 0% here can be worth 85% the
            # moment its twin is removed. Saying the "order might flip"
            # badly undersells that.
            _emit(_wrap(
                "    A tree picks ONE column at every split, so when two carry "
                "the same information the marginally better one wins every "
                "time and the other is left near zero. A column showing 0% "
                "here is not necessarily useless - it may just be standing "
                "behind its twin.",
                first="    ", indent="    "))
        else:
            _emit(_wrap(
                "    A linear model splits the weight between columns that "
                "move together, and the split is arbitrary - retrain with a "
                "different random_state and it can shift.",
                first="    ", indent="    "))

        _emit(_wrap(
            f"    Read them as one group that matters, not as a league table. "
            f"No importance measure can separate entangled columns - "
            f"permutation included, because shuffling one lets the other "
            f"quietly cover for it.",
            first="    ", indent="    "))
        _emit(_wrap(
            f"    To find out what a column is really worth, drop it and "
            f"retrain:",
            first="    ", indent="    "))
        _emit(f"        kami.train(df.drop(columns=['{a}']), "
              f"target='{result.target}')")
        _emit(_wrap(
            f"    If the score barely moves, the others were carrying the same "
            f"signal all along. If it collapses, that column really was doing "
            f"the work.",
            first="    ", indent="    "))
    if mode == "linear" and signed is not None:
        _emit(_wrap(
            "    These are standardized coefficients: each one is the effect of moving "
            "that column by one standard deviation, so they're on a common footing and "
            "can be compared. + pushes the prediction up, - pushes it down.",
            first="    ", indent="    "))
    elif mode == "tree":
        _emit(_wrap(
            "    Importance is the share of the model's decisions a column drives - it "
            "shows strength, not direction (whether it pushes the answer up or down).",
            first="    ", indent="    "))
        _emit(_wrap(
            "    One caution: this measure quietly favours columns with many distinct "
            "values. An ID or a timestamp can rank high purely for having lots of values "
            "to split on, not because it predicts anything. If something implausible is "
            "at the top, that's usually why.",
            first="    ", indent="    "))

    if not chart:
        return None

    # --- bar chart ---
    bar_names = [str(names[i]) for i in order][::-1]      # reversed: strongest at the top
    bar_vals = [vals[i] for i in order][::-1]
    plt = _get_plt()
    fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(bar_names))))
    ax.barh(bar_names, bar_vals, edgecolor="white")
    ax.set_xlabel(kind)
    ax.set_title(f"Top features driving '{result.target}'")
    _finish_plot(fig, plt, save)
    return None


def _auto_whatif_values(result, base_row: dict, feature: str):
    """Pick a sensible set of values to sweep a feature across, if the user gives none."""
    base = base_row.get(feature, result._impute.get(feature))
    if isinstance(base, bool):
        return [False, True]
    # categorical: recover the categories seen during training from the encoded columns
    if feature in result._text_cols:
        prefix = feature + "_"
        cats = [c[len(prefix):] for c in result.feature_columns if c.startswith(prefix)]
        return cats or None
    # numeric: spread around the base value (or the training median if base is missing)
    try:
        base = float(base)
    except (TypeError, ValueError):
        return None
    if base == 0:
        return [0, 1, 2, 3, 4]
    vals = [0.5 * base, 0.75 * base, base, 1.25 * base, 1.5 * base]
    return [round(v, 2) if abs(v) < 1000 else round(v) for v in vals]


def whatif(result, base_row: dict, feature: str, values=None, show: bool = True):
    """See how the prediction changes as you vary ONE input column.

    Hold the other columns fixed at base_row, sweep `feature` across `values` (or an
    automatic range), and show the predicted result at each step. A simple way to ask
    'what would happen to the prediction if this column were higher/lower/different?'

    Example:
        result = kami.train(df, target='price')
        kami.whatif(result, {'sqft': 1500, 'bedrooms': 3}, feature='sqft',
                    values=[1000, 1500, 2000, 2500])
    """
    if not isinstance(result, KamiResult):
        raise ValueError(
            "kami.whatif() expects the result from kami.train() as its first argument."
        )
    if not isinstance(base_row, dict):
        raise ValueError(
            "base_row should be a dict of your input columns, "
            "e.g. {'sqft': 1500, 'bedrooms': 3}."
        )
    if feature not in result.input_columns:
        raise ValueError(
            f"'{feature}' isn't one of the columns this model was trained on.\n"
            f"   You can vary any of: {result.input_columns}"
        )
    if values is None:
        values = _auto_whatif_values(result, base_row, feature)
    if not values:
        raise ValueError(
            f"I couldn't auto-pick values for '{feature}'. Pass some yourself, "
            f"e.g. values=[...]."
        )

    rows = []
    for v in values:
        row = dict(base_row)
        row[feature] = v
        rows.append((v, result.predict(row, show=False)[0]))

    if show:
        def _fmt(p):
            return f"{p:.3f}" if result.task == "regression" else str(p)

        _show_scorecard(
            [(f"{feature} = {v}", _fmt(p)) for v, p in rows], "guide",
            title=f"WHAT-IF: predicted '{result.target}' as '{feature}' changes",
        )
        first_v, first_p = rows[0]
        last_v, last_p = rows[-1]
        is_cat = feature in result._text_cols
        if result.task == "regression":
            if is_cat:
                best_v, best_p = max(rows, key=lambda r: r[1])
                worst_v, worst_p = min(rows, key=lambda r: r[1])
                _emit(_wrap(
                    f"Kami: Predicted '{result.target}' is highest at '{feature}' = {best_v} "
                    f"({best_p:.3f}) and lowest at '{feature}' = {worst_v} ({worst_p:.3f})."))
            else:
                diff = last_p - first_p
                direction = "rises" if diff > 0 else ("falls" if diff < 0 else "barely moves")
                _emit(_wrap(
                    f"Kami: As '{feature}' goes from {first_v} to {last_v}, the predicted "
                    f"'{result.target}' {direction} from {first_p:.3f} to {last_p:.3f} "
                    f"(a change of {diff:+.3f})."))
        else:
            distinct = list(dict.fromkeys(p for _, p in rows))
            if len(distinct) == 1:
                _emit(_wrap(
                    f"Kami: Across these values of '{feature}', the predicted '{result.target}' "
                    f"stays {distinct[0]} - on its own, this column doesn't change the outcome "
                    f"here."))
            else:
                _emit(_wrap(
                    f"Kami: The predicted '{result.target}' changes as '{feature}' changes - "
                    f"the table above shows which value gives which prediction."))
        _emit(_wrap("    (Every other column was held fixed at your base_row.)",
                    first="    ", indent="    "))
    return rows


def quickplot(data: pd.DataFrame, max_panels: int = 6, save: str = None) -> None:
    """A fast visual overview of a dataset, in one grid.

    Draws a histogram for each numeric column and a bar chart of the top categories
    for each text column (up to max_panels). A quick way to eyeball your data before
    you dig in.

    Example:  kami.quickplot(df)
    """
    if not isinstance(data, pd.DataFrame):
        raise ValueError("kami.quickplot expects your data as a table (a pandas DataFrame).")
    num_cols = list(data.select_dtypes("number").columns)
    text_cols = [
        c for c in data.columns
        if not pd.api.types.is_numeric_dtype(data[c])
        and not pd.api.types.is_datetime64_any_dtype(data[c])
    ]
    panels = [("hist", c) for c in num_cols] + [("bar", c) for c in text_cols]
    if not panels:
        raise ValueError(
            "Nothing to plot - kami.quickplot needs at least one numeric or text column."
        )
    panels = panels[:max_panels]
    _emit(_wrap(
        f"Kami: Quick look at {len(data):,} rows - showing {len(panels)} of your "
        f"{data.shape[1]} columns ({len(num_cols)} numeric, {len(text_cols)} text)."))

    # How to READ these, printed before the window opens. A chart with no
    # axis labels is a picture, not information - a user reported getting a
    # screenful of plots and having no idea what x or y meant on any of them.
    n_hist = sum(1 for k, _ in panels if k == "hist")
    n_bar = len(panels) - n_hist
    _emit("")
    _emit("   HOW TO READ THESE")
    _emit("   " + "-" * 62)
    if n_hist:
        _emit(_wrap(
            "   Histogram (number columns): the x-axis is the VALUE of that "
            "column, split into bins. The y-axis is HOW MANY ROWS fell into "
            "each bin. One tall bar on the left with a long tail right means "
            "most rows are small and a few are huge - a skew, which is worth "
            "knowing before you model.", first="   ", indent="   "))
        _emit("")
    if n_bar:
        _emit(_wrap(
            "   Bar chart (text columns): each bar is one category, and its "
            "height is HOW MANY ROWS have that value. Bars of wildly "
            "different heights mean an imbalanced column. Two bars that look "
            "like the same word are a case or spacing problem - run "
            "kami.clean(df).", first="   ", indent="   "))
        _emit("")

    n = len(panels)
    ncols = 1 if n == 1 else (2 if n <= 4 else 3)
    nrows = (n + ncols - 1) // ncols
    plt = _get_plt()
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 3.8 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (kind, col) in zip(axes, panels):
        if kind == "hist":
            vals = data[col].dropna()
            bins = min(30, max(5, int(np.sqrt(max(len(vals), 1)))))
            ax.hist(vals, bins=bins, edgecolor="white")
            ax.set_title(f"Distribution of '{col}'", fontsize=10)
            ax.set_xlabel(f"{col}  (value)", fontsize=9)
            ax.set_ylabel("number of rows", fontsize=9)
        else:
            counts = data[col].value_counts().head(8)
            ax.bar([str(i) for i in counts.index], counts.values, edgecolor="white")
            shown = min(8, int(data[col].nunique()))
            ax.set_title(f"Most common values in '{col}'", fontsize=10)
            ax.set_xlabel(f"{col}  (top {shown} categories)", fontsize=9)
            ax.set_ylabel("number of rows", fontsize=9)
            ax.tick_params(axis="x", rotation=45, labelsize=8)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(f"Quick look at your data  -  {len(data):,} rows", fontsize=12)
    fig.tight_layout()
    _finish_plot(fig, plt, save)
    return None


def suggest_charts(data: pd.DataFrame) -> None:
    """Suggest which charts suit your data, with ready-to-run examples.

    Looks at your column types and recommends the charts that make sense, plus a note
    on which read best for different audiences.

    Example:  kami.suggest_charts(df)
    """
    if not isinstance(data, pd.DataFrame):
        raise ValueError("kami.suggest_charts expects your data as a table (a pandas DataFrame).")
    num = list(data.select_dtypes("number").columns)
    cat = [c for c in data.columns
           if not pd.api.types.is_numeric_dtype(data[c])
           and not pd.api.types.is_datetime64_any_dtype(data[c])
           and data[c].nunique(dropna=True) <= 30]
    dates = [c for c in data.columns if pd.api.types.is_datetime64_any_dtype(data[c])]
    if not (num or cat or dates):
        raise ValueError(
            "I couldn't find numeric, category, or date columns to chart. "
            "df = kami.fix_types(df) often helps - it converts columns that "
            "came in as the wrong type."
        )

    _emit(_wrap(f"Kami: Chart ideas for your data ({len(num)} numeric, "
                f"{len(cat)} category column(s)):"))
    _emit("")

    if num or cat:
        _emit("   See how ONE column is spread out:")
        if num:
            _emit(f"     kami.hist(df, '{num[0]}')        # the shape of a number column")
        if cat:
            _emit(f"     kami.bar(df, '{cat[0]}')         # how many rows per category")
            _emit(f"     kami.pie(df, '{cat[0]}')         # the same, as shares of the whole")
        _emit("")

    rel = []
    if len(num) >= 2:
        rel.append(f"     kami.scatter(df, '{num[0]}', '{num[1]}')   # do two numbers move together?")
        rel.append("     kami.heatmap(df)                  # every numeric pair at once")
    if cat and num:
        rel.append(f"     kami.bar(df, '{cat[0]}', '{num[0]}')   # average '{num[0]}' per '{cat[0]}'")
    if dates and num:
        rel.append(f"     kami.line(df, '{dates[0]}', '{num[0]}')   # '{num[0]}' over time")
    if rel:
        _emit("   See how columns RELATE to each other:")
        for r in rel:
            _emit(r)
        _emit("")

    _emit("   A quick overview of everything at once:")
    _emit("     kami.quickplot(df)")
    _emit("")
    _emit(_wrap(
        "Tip: bars and pies read most easily for non-technical audiences; scatter plots and "
        "heatmaps are better for spotting relationships while you analyse.",
        first="   ", indent="   "))
    return None


def heatmap(data: pd.DataFrame, save: str = None, notes: bool = True) -> None:
    """Correlation heatmap of the numeric columns - shows which ones move together.

    Strong colours (near +1 or -1) mean two columns are closely related. It's also
    a quick way to spot a feature that's suspiciously close to your target.

    Example:  kami.heatmap(df)
    """
    if not isinstance(data, pd.DataFrame):
        raise ValueError("kami.heatmap expects your data as a table (a pandas DataFrame).")
    num = data.select_dtypes("number")
    if num.shape[1] < 2:
        raise ValueError(
            "Need at least two numeric columns to show correlations - this data has "
            f"{num.shape[1]}."
        )
    corr = num.corr()
    if notes:
        yours = None
        try:
            c = corr.abs().to_numpy().copy()
            np.fill_diagonal(c, 0.0)
            idx = np.unravel_index(int(np.argmax(c)), c.shape)
            r = float(corr.to_numpy()[idx])
            yours = (f"the strongest link is between '{corr.columns[idx[0]]}' and "
                     f"'{corr.columns[idx[1]]}' (correlation {r:+.2f}).")
        except Exception:
            pass
        _chart_note(
            "how strongly each pair of numeric columns moves together. Warm (near +1) means "
            "they rise together; cool (near -1) means one rises as the other falls; pale/near "
            "zero means little link. A value very close to your target can be a leakage warning.",
            yours,
        )
    plt = _get_plt()
    size = min(2 + 0.6 * len(corr), 12)
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), list(corr.columns), rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), list(corr.columns))
    # Both axes list the SAME columns - the single most confusing thing about a
    # heatmap the first time you meet one. Say it on the axes themselves.
    ax.set_xlabel("every numeric column", fontsize=9)
    ax.set_ylabel("every numeric column (the same list)", fontsize=9)
    ax.set_title("How strongly each PAIR of columns moves together\n"
                 "each square = one pair;  +1 rise together,  -1 opposite,  "
                 "0 unrelated", fontsize=10)
    if len(corr) <= 12:
        for i in range(len(corr)):
            for j in range(len(corr)):
                v = corr.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(v) > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _finish_plot(fig, plt, save)


def pie(data: pd.DataFrame, column: str, save: str = None, notes: bool = True) -> None:
    """Pie chart of the share of each category in one column.

    (Bigger categories beyond the top few are grouped into 'Other' so it stays readable.)

    Example:  kami.pie(df, 'type')
    """
    _require_columns(data, [column])
    if notes:
        vc = data[column].value_counts()
        yours = (f"the biggest slice is '{vc.index[0]}' at {vc.iloc[0] / vc.sum():.0%} of rows."
                 if len(vc) else None)
        _chart_note(
            f"each slice is one category of '{column}', sized by how common it is. Easiest to "
            f"read when there are only a few categories.",
            yours,
        )
    counts = data[column].value_counts()
    if len(counts) > 8:
        top = counts.head(7)
        counts = pd.concat([top, pd.Series({"Other": int(counts.iloc[7:].sum())})])
    plt = _get_plt()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(counts.values, labels=[str(i) for i in counts.index],
           autopct="%1.0f%%", startangle=90)
    ax.set_title(f"Share of {column}")
    _finish_plot(fig, plt, save)


# ======================================================================
# DATA-QUALITY AUDIT  -  kami.audit(df, target='...')
# Checks the common problems that quietly hurt a model and explains each
# one in plain English, with a recommendation.
# ======================================================================

def _pct(n, total) -> str:
    return f"{(100.0 * n / total):.0f}%" if total else "0%"


def audit(data: pd.DataFrame, target: str = None) -> None:
    """Check a dataset for the common problems that quietly hurt a model.

    Reports missing values, duplicate rows, high-cardinality text columns,
    constant columns, ID-like columns, dataset size, and possible leakage -
    each in plain English with a recommendation. Pass target='...' to also
    check for features that look suspiciously close to the answer.

    Example:  kami.audit(df, target='price')
    """
    _require_dataframe(data, "kami.audit")
    if target is not None and target not in data.columns:
        raise ValueError(
            f"There is no column called '{target}'. Your columns are: {list(data.columns)}"
        )

    n_rows, n_cols = len(data), data.shape[1]
    _emit("Kami is auditing your data for common problems...")
    _emit("")
    _emit(f"   Shape: {n_rows:,} rows x {n_cols} columns"
          + (f"   (target: '{target}')" if target else ""))
    findings = []
    features = data.drop(columns=[target]) if target else data

    # 1. missing values
    _emit("\n   1. MISSING VALUES")
    miss = data.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    if len(miss) == 0:
        _emit("      None - every cell is filled.")
    else:
        for col, n in miss.items():
            _emit(f"      - {col}: {int(n):,} missing ({_pct(n, n_rows)})")
        _emit(_wrap("Recommend: kami.train fills these for you (numbers -> median, text -> "
                    "'Missing'), or use missing='drop' to remove those rows. A column that is "
                    "mostly empty is often better dropped entirely.",
                    first="      ", indent="      "))
        findings.append(f"{len(miss)} column(s) with missing values")

    # 2. duplicate rows
    _emit("\n   2. DUPLICATE ROWS")
    dups = int(data.duplicated().sum())
    if dups == 0:
        _emit("      None.")
    else:
        _emit(f"      - {dups:,} duplicate row(s) ({_pct(dups, n_rows)} of the data).")
        _emit(_wrap("Recommend: duplicates can make a model look better than it is, because "
                    "the same row can land in both the training and testing halves. Consider "
                    "df = df.drop_duplicates().",
                    first="      ", indent="      "))
        findings.append(f"{dups} duplicate rows")

    # 3. high-cardinality text columns
    _emit("\n   3. HIGH-CARDINALITY TEXT COLUMNS")
    text_cols = [c for c in features.columns
                 if not pd.api.types.is_numeric_dtype(features[c])
                 and not pd.api.types.is_bool_dtype(features[c])
                 and not pd.api.types.is_datetime64_any_dtype(features[c])]
    high_card = [(c, int(features[c].nunique())) for c in text_cols if features[c].nunique() > 50]
    if not high_card:
        _emit("      None - text columns have a manageable number of categories.")
    else:
        for c, k in high_card:
            _emit(f"      - {c}: {k:,} distinct values")
        _emit(_wrap("Recommend: one-hot encoding turns each category into its own 0/1 column, "
                    "so a column with very many categories explodes into very many columns - "
                    "which slows training and invites overfitting. Consider grouping rare "
                    "categories into 'Other', or dropping the column if it just labels rows.",
                    first="      ", indent="      "))
        findings.append(f"{len(high_card)} high-cardinality text column(s)")

    # 4. constant / near-constant columns
    _emit("\n   4. CONSTANT / NEAR-CONSTANT COLUMNS")
    flat = []
    for c in features.columns:
        vc = features[c].value_counts(normalize=True, dropna=False)
        if len(vc) <= 1 or float(vc.iloc[0]) >= 0.95:
            flat.append((c, float(vc.iloc[0]) if len(vc) else 1.0))
    if not flat:
        _emit("      None.")
    else:
        for c, frac in flat:
            _emit(f"      - {c}: one value covers {frac * 100:.0f}% of rows")
        _emit(_wrap("Recommend: a column that is almost always the same value carries almost "
                    "no information, so it rarely helps the model - consider dropping it.",
                    first="      ", indent="      "))
        findings.append(f"{len(flat)} near-constant column(s)")

    # 5. ID-like columns
    _emit("\n   5. ID-LIKE COLUMNS")
    id_cols = _find_id_like(features)
    if not id_cols:
        _emit("      None.")
    else:
        _emit(f"      - {id_cols}")
        _emit(_wrap("Recommend: these look like labels - a unique value per row (names, IDs). "
                    "kami.train drops them automatically, because they identify rows rather "
                    "than help predict.",
                    first="      ", indent="      "))

    # 6. dataset size
    _emit("\n   6. DATASET SIZE")
    if n_rows < 50:
        _emit(f"      - Only {n_rows} rows - that's quite small.")
        _emit(_wrap("Scores can be unreliable and models can simply memorise the data. Treat "
                    "results as rough, and gather more rows if you can.",
                    first="        ", indent="        "))
        findings.append("very small dataset")
    elif n_rows < 10 * max(n_cols, 1):
        _emit(f"      - {n_rows} rows for {n_cols} columns is on the small side.")
        _emit(_wrap("A rough rule of thumb is to want many more rows than columns; more data "
                    "usually helps.",
                    first="        ", indent="        "))
        findings.append("few rows relative to columns")
    else:
        _emit(f"      - {n_rows:,} rows looks like enough to train on.")

    # 7. possible leakage (needs a target)
    if target is not None:
        _emit("\n   7. POSSIBLE LEAKAGE")
        leak = []
        if pd.api.types.is_numeric_dtype(data[target]):
            for c in features.select_dtypes("number").columns:
                try:
                    corr = float(data[c].corr(data[target]))
                except Exception:
                    corr = float("nan")
                if pd.notna(corr) and abs(corr) >= 0.95:
                    leak.append(f"{c}: {corr:+.2f} correlation with '{target}'")
        else:
            for c in features.columns:
                if features[c].nunique() <= 1 or features[c].nunique() >= n_rows:
                    continue
                grp = data.groupby(c, observed=True)[target].nunique()
                if (grp <= 1).all():
                    leak.append(f"{c}: each of its values maps to exactly one '{target}'")
        # name-based: a column named like the target is often derived from it
        for c in _name_leak_suspects(target, list(features.columns)):
            note = f"{c}: its name looks derived from '{target}'"
            if not any(str(item).startswith(f"{c}:") for item in leak):
                leak.append(note)
        if not leak:
            _emit("      None obvious from the quick checks.")
        else:
            for item in leak:
                _emit(f"      - {item}")
            findings.append(f"{len(leak)} possible-leakage feature(s)")
        _emit(_wrap("Heads up: a feature this tightly tied to the target MIGHT be leakage - "
                    "information you would not actually have at prediction time (for example, "
                    "a value worked out from the answer). Kami can only flag suspects; you "
                    "decide. Also check that every feature would genuinely be known BEFORE "
                    "the prediction is made.",
                    first="      ", indent="      "))

    # summary
    _emit("\n   " + "-" * 50)
    if findings:
        _emit("   SUMMARY - worth a look:")
        for f in findings:
            _emit(f"      - {f}")
    else:
        _emit("   SUMMARY: no major data-quality problems jumped out. Nice.")


# ======================================================================
# DATASET UNDERSTANDING  -  kami.recommend(df)  and  kami.report(df)
# Help a beginner answer "what's in this data?" and "what should I predict?"
# Both reuse the same internal helpers as look()/audit() - no duplicated logic.
# ======================================================================

_COMMON_TARGET_NAMES = {
    "price", "target", "label", "churn", "outcome", "result", "y", "salary",
    "class", "sales", "score", "rating", "revenue", "profit", "status",
    "is_legendary", "legendary", "default", "survived", "quality", "grade",
    "cost", "amount", "won", "win", "success", "fraud", "spam",
}


_TARGET_NAME_STEMS = (
    "price", "salary", "cost", "amount", "revenue", "profit", "sales", "income",
    "payment", "fee", "charge", "rate", "score", "rating", "churn", "fraud",
    "default", "target", "label", "outcome",
)


def _rank_targets(data: pd.DataFrame):
    """Rank columns by how likely they are to be the thing you'd want to predict.

    Returns a list of (column, task, n_unique) best-guess-first. Shared by
    kami.recommend() and kami.report() so the logic lives in one place.
    """
    n = len(data)
    ids = set(_find_id_like(data))
    scored = []
    for col in data.columns:
        s = data[col]
        n_unique = int(s.nunique(dropna=True))
        if n_unique <= 1:
            continue                                   # constants aren't targets
        if pd.api.types.is_datetime64_any_dtype(s):
            continue                                   # dates are rarely the target
        is_num = pd.api.types.is_numeric_dtype(s)
        is_bool = pd.api.types.is_bool_dtype(s)
        numeric_text = (not is_num and not is_bool
                        and _numeric_text_fraction(s) >= _NUMERIC_TEXT_MIN)
        numlike = is_num or numeric_text
        if col in ids and not numeric_text:
            continue                                   # IDs (a number-in-text isn't an ID)
        if not numlike and not is_bool and n_unique > 0.5 * n:
            continue                                   # free-text / near-unique text
        task = _detect_task(s, None)
        score = 0.0
        name = str(col).lower()
        if name in _COMMON_TARGET_NAMES or any(
                stem in name for stem in _TARGET_NAME_STEMS):
            score += 3
        if task == "classification":
            score += 2 if 2 <= n_unique <= 10 else (1 if n_unique <= 20 else 0)
        else:
            score += 2                                 # a continuous number is a fine target
            if numlike and 20 <= n_unique <= 0.5 * n:
                score += 1                             # a classic regression target shape
        if is_bool:
            score += 1                                 # clean yes/no
        score -= 2 * float(s.isna().mean())            # missing-heavy columns are worse
        scored.append((score, col, task, n_unique))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [(col, task, n_unique) for _, col, task, n_unique in scored]


def _task_phrase(task: str) -> str:
    return "regression (predict a number)" if task == "regression" else "classification (sort into groups)"


def recommend(data: pd.DataFrame) -> None:
    """Suggest which column you might want to predict (your 'target'), best guess first.

    These are only guesses based on each column's type and how many distinct values it
    has - you know your data best. Example:  kami.recommend(df)
    """
    _require_dataframe(data, "kami.recommend")
    ranked = _rank_targets(data)
    _emit("Kami: Likely columns to predict (your 'target') - best guess first:")
    _emit("")
    if not ranked:
        _emit("   Hmm, nothing stood out as an obvious target. You can still pick any")
        _emit("   column yourself with kami.train(df, target='your_column').")
        return
    for i, (col, task, n_unique) in enumerate(ranked[:5], start=1):
        _emit(f"   {i}. {col}")
        _emit(f"        {_task_phrase(task)}   ({n_unique:,} distinct values)")
    top = ranked[0][0]
    _emit("")
    _emit(_wrap(
        f"These are guesses, not certainties - pick the one you actually care about. "
        f"To start: result = kami.train(df, target='{top}').",
        first="   ", indent="   ",
    ))


def report(data: pd.DataFrame) -> None:
    """A quick, high-level summary of a dataset - the 'what have I got here?' view.

    Complements kami.look(df) (column-by-column detail) and kami.audit(df) (data
    problems). Example:  kami.report(df)
    """
    _require_dataframe(data, "kami.report")
    n, m = len(data), data.shape[1]
    _emit("Kami: Dataset report")
    _emit("")
    _emit(f"   Size: {n:,} rows x {m} columns")

    # column-type breakdown (reusing the same plain-English labels as look())
    buckets = {"number": 0, "text": 0, "true/false": 0, "dates": 0, "categories": 0}
    for c in data.columns:
        t = _plain_dtype(data[c])
        key = "number" if t in ("whole numbers", "decimal numbers") else t
        buckets[key] = buckets.get(key, 0) + 1
    _emit("   Column types:")
    labels = {"number": "number", "text": "text", "true/false": "true/false",
              "dates": "date", "categories": "category"}
    for key, count in buckets.items():
        if count:
            _emit(f"      - {count} {labels[key]} column{'s' if count != 1 else ''}")

    # missing
    miss = data.isna().sum()
    miss = miss[miss > 0]
    if len(miss) == 0:
        _emit("   Missing values: none.")
    else:
        names = ", ".join(str(c) for c in miss.index[:6]) + (" ..." if len(miss) > 6 else "")
        _emit(f"   Missing values: {int(miss.sum()):,} total, in {len(miss)} column(s) ({names}).")

    # duplicates
    dups = int(data.duplicated().sum())
    _emit(f"   Duplicate rows: {dups:,}" + (f" ({_pct(dups, n)})" if dups else ""))

    # high-cardinality text
    text_cols = [c for c in _text_columns(data)
                 if not pd.api.types.is_datetime64_any_dtype(data[c]) and data[c].nunique() > 50]
    if text_cols:
        _emit(f"   High-cardinality text columns: {text_cols}")

    # id-like
    ids = _find_id_like(data)
    if ids:
        _emit(f"   Possible ID columns: {ids}")

    # target candidates (reuse the ranker)
    ranked = _rank_targets(data)
    if ranked:
        names = ", ".join(col for col, _, _ in ranked[:3])
        _emit(f"   Likely columns to predict: {names}")

    _emit("")
    _emit(_wrap(
        "Next: kami.recommend(df) ranks the targets in more detail, kami.audit(df) digs "
        "into data-quality problems, and kami.look(df) shows every column one by one.",
        first="   ", indent="   ",
    ))


# ======================================================================
# THE CLEANING TOOLKIT
#
# Cleaning is not one action, it is eight or nine separate decisions, and
# which of them apply depends entirely on the dataset in front of you. A
# single clean() that does all of them at once is convenient and teaches
# nothing: you cannot see what changed, you cannot undo one piece, and you
# never learn the names of the operations you'll be asked about in an
# interview.
#
# So every step is its own function. Each one:
#   - says what it is about to do, in plain English
#   - says WHY that step exists at all
#   - shows before -> after, so the effect is visible
#   - returns a COPY, so your original is never damaged
#
# Order matters, and the order below is the conventional one. Column names
# first (everything else refers to them), then placeholder text -> real
# blanks (so emptiness is countable), then spaces and case (so values that
# are secretly identical become identical), THEN duplicates - because two
# rows reading 'Texas ' and 'texas' are not duplicates until you have fixed
# the spaces and the case. Dropping duplicates first would miss them.
# ======================================================================


def _clean_intro(title: str, what: str, why: str, explain: str) -> None:
    """Consistent header for every cleaning step: what, then why."""
    _say("", explain, 1)
    _say(f"   {title}", explain, 1)
    _say("   " + "=" * 62, explain, 1)
    _say(_wrap(f"   What this does:  {what}", first="   ", indent="                    "),
         explain, 1)
    _say("", explain, 1)
    _say(_wrap(f"   Why it matters:  {why}", first="   ", indent="                    "),
         explain, 1)
    _say("", explain, 1)


def _clean_outro(changed: str, nxt, explain: str) -> None:
    """Consistent footer: what actually changed, and where to go next."""
    _say("", explain, 1)
    _say(f"   {changed}", explain, 1)
    if nxt:
        _say("", explain, 1)
        lines = [nxt] if isinstance(nxt, str) else list(nxt)
        for i, line in enumerate(lines):
            _say(("   Next:  " if i == 0 else "          ") + line, explain, 1)
    _say("", explain, 1)


def _is_text_series(s: pd.Series) -> bool:
    """True if this column holds text - on ANY pandas version.

    pandas has had three spellings for a text column: plain `object` (classic),
    the `string` extension dtype (1.0+), and the new `str` dtype that pandas
    3.0 gives you straight out of read_csv. Checking for only some of them is a
    silent failure, not a loud one: every cleaning step skips the column, finds
    nothing to fix, and cheerfully reports that your data was already tidy.
    That is exactly what happened here, twice, because the check was written
    from memory instead of against a real frame.

    Written as an exclusion rather than a whitelist so a fourth spelling
    doesn't reintroduce the same bug.
    """
    if isinstance(s.dtype, pd.CategoricalDtype):
        return False
    if (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
            or pd.api.types.is_datetime64_any_dtype(s)
            or pd.api.types.is_timedelta64_dtype(s)):
        return False
    return True


def _pick_columns(df: pd.DataFrame, columns, func: str, text_only: bool = True):
    """Resolve a user's `columns=` argument, or default to every text column.

    Passing one name as a plain string is the commonest thing a beginner does,
    so it is accepted rather than punished.
    """
    if columns is not None:
        if isinstance(columns, str):
            columns = [columns]
        columns = list(columns)
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise ValueError(
                f"{func}: these column(s) aren't in your data: {missing}\n"
                f"   Your columns are: {list(df.columns)}"
            )
        return columns
    if not text_only:
        return list(df.columns)
    return [c for c in df.columns if _is_text_series(df[c])]


def fix_column_names(data: pd.DataFrame, style: str = "snake",
                     explain: str = "guide") -> pd.DataFrame:
    """Tidy the COLUMN NAMES (not the data): trim spaces, standardise, de-duplicate.

    style='snake' (default) -> 'Total Sales ' becomes 'total_sales'
    style='trim'            -> only removes leading/trailing spaces
    style='lower'           -> lowercase, spaces kept

    Example:  df = kami.fix_column_names(df)
    """
    _require_dataframe(data, "kami.fix_column_names")
    explain = _check_explain(explain)
    if style not in ("snake", "trim", "lower"):
        raise ValueError(
            f"style must be 'snake', 'trim' or 'lower', but you passed '{style}'.\n"
            "   'snake' -> total_sales   'trim' -> removes spaces only   "
            "'lower' -> lowercase")
    df = data.copy()

    _clean_intro(
        "FIX COLUMN NAMES",
        f"rewrites your column names in '{style}' style and makes any "
        f"repeated name unique.",
        "A name with a stray space or a capital is a name you will mistype. "
        "df['Total Sales '] and df['Total Sales'] are different columns to "
        "Python, and the error you get says only 'KeyError', which tells you "
        "nothing. snake_case is the convention in Python data work because it "
        "never needs quoting or shift-key guessing.",
        explain)

    def one(name: str) -> str:
        n = str(name).strip()
        if style == "trim":
            return n
        if style == "lower":
            return n.lower()
        n = re.sub(r"[^\w\s]", "", n)          # drop punctuation
        n = re.sub(r"\s+", "_", n.strip())     # spaces -> underscores
        n = re.sub(r"_+", "_", n)              # collapse runs
        return n.lower().strip("_")

    new = [one(c) for c in df.columns]

    # Make repeats unique. Two columns with the same name is a genuine trap:
    # df['dup'] silently returns a DataFrame instead of a Series.
    seen, out, renamed_dupes = {}, [], 0
    for n in new:
        if n in seen:
            seen[n] += 1
            out.append(f"{n}_{seen[n]}")
            renamed_dupes += 1
        else:
            seen[n] = 1
            out.append(n)

    changes = [(a, b) for a, b in zip(df.columns, out) if str(a) != b]
    df.columns = out

    if changes:
        width = min(34, max(len(str(a)) for a, _ in changes))
        for a, b in changes[:20]:
            _say(f"      {str(a)[:width]:<{width}}  ->  {b}", explain, 1)
        if len(changes) > 20:
            _say(f"      ... and {len(changes) - 20} more", explain, 1)
    if renamed_dupes:
        _say("", explain, 1)
        _say(_wrap(f"   {renamed_dupes} name(s) were repeated and got a number "
                   f"added. Worth knowing why that matters: with two columns "
                   f"both called 'dup', df['dup'] hands you BOTH of them as a "
                   f"table instead of one column, and every later step "
                   f"misbehaves in a way that's hard to trace.",
                   first="   ", indent="   "), explain, 1)

    _clean_outro(
        f"Renamed {len(changes)} of {len(out)} column(s)."
        if changes else "No column names needed changing.",
        "df = kami.fix_missing_tokens(df)   - turn 'NA' and '?' into real blanks",
        explain)
    return df


def fix_missing_tokens(data: pd.DataFrame, columns=None, extra=None,
                       explain: str = "guide") -> pd.DataFrame:
    """Turn placeholder text ('NA', 'null', '?', '-', 'unknown') into real blanks.

    extra=['n.v.t.', 'geen']  adds your own placeholders to the list.

    Example:  df = kami.fix_missing_tokens(df)
    """
    _require_dataframe(data, "kami.fix_missing_tokens")
    explain = _check_explain(explain)
    df = data.copy()
    cols = _pick_columns(df, columns, "kami.fix_missing_tokens")

    tokens = set(_NULL_TOKENS)
    if extra:
        if isinstance(extra, str):
            extra = [extra]
        tokens |= {str(t).strip().lower() for t in extra}

    _clean_intro(
        "FIX MISSING TOKENS",
        f"finds text like 'NA', 'null', '?', '-' and 'unknown' in "
        f"{len(cols)} column(s) and replaces it with a real blank.",
        "Missing data written as the word 'NA' is not missing to a computer, "
        "it is the two-letter string 'NA'. It survives every count, it makes "
        "a number column stay text, and df.isna() reports zero missing values "
        "in a column that is full of holes. You cannot fix a problem you "
        "cannot count.",
        explain)

    total, per_col = 0, []
    for col in cols:
        s = df[col]
        if not _is_text_series(s):
            continue
        hit = s.map(lambda x: isinstance(x, str) and x.strip().lower() in tokens)
        n = int(hit.sum())
        if n:
            df[col] = s.mask(hit, np.nan)
            per_col.append((col, n))
            total += n

    for col, n in per_col[:15]:
        was = int(data[col].isna().sum())
        now = int(df[col].isna().sum())
        _say(f"      {str(col)[:30]:<30}  {n:>6,} placeholder(s)   "
             f"blanks {was:,} -> {now:,}", explain, 1)
    if len(per_col) > 15:
        _say(f"      ... and {len(per_col) - 15} more column(s)", explain, 1)

    _clean_outro(
        f"Converted {total:,} placeholder value(s) across {len(per_col)} column(s)."
        if total else "No placeholder text found - your blanks were already real blanks.",
        "df = kami.fix_spaces(df)   - remove stray spaces around text",
        explain)
    return df


def fix_spaces(data: pd.DataFrame, columns=None, collapse: bool = True,
               explain: str = "guide") -> pd.DataFrame:
    """Remove stray spaces from text values: around the edges, and (optionally) inside.

    collapse=True (default) also turns runs of spaces into one: 'New   York' -> 'New York'.

    Example:  df = kami.fix_spaces(df)
    """
    _require_dataframe(data, "kami.fix_spaces")
    explain = _check_explain(explain)
    df = data.copy()
    cols = _pick_columns(df, columns, "kami.fix_spaces")

    _clean_intro(
        "FIX SPACES",
        f"trims spaces from the start and end of every text value in "
        f"{len(cols)} column(s)"
        + (", and collapses runs of spaces inside them." if collapse else "."),
        "'Texas ' and 'Texas' look identical on screen and are two different "
        "values to a computer. This is the single most common reason a count "
        "comes out wrong, a join silently drops rows, or a category appears "
        "twice in a chart. Nobody ever spots it by eye.",
        explain)

    def one(x):
        if not isinstance(x, str):
            return x
        return re.sub(r"\s+", " ", x).strip() if collapse else x.strip()

    total, per_col = 0, []
    for col in cols:
        s = df[col]
        if not _is_text_series(s):
            continue
        fixed = s.map(one)
        n = int((fixed.ne(s) & s.notna()).sum())
        if n:
            before = int(s.dropna().nunique())
            df[col] = fixed
            after = int(fixed.dropna().nunique())
            per_col.append((col, n, before, after))
            total += n

    for col, n, before, after in per_col[:15]:
        note = f"   distinct {before:,} -> {after:,}" if after < before else ""
        _say(f"      {str(col)[:30]:<30}  {n:>6,} value(s) trimmed{note}",
             explain, 1)
    if len(per_col) > 15:
        _say(f"      ... and {len(per_col) - 15} more column(s)", explain, 1)

    collapsed = sum(1 for _, _, b, a in per_col if a < b)
    if collapsed:
        _say("", explain, 1)
        _say(_wrap(f"   Notice the 'distinct' counts falling in {collapsed} "
                   f"column(s). Those are values that were always the same "
                   f"thing and were being counted separately. That is the "
                   f"whole point of this step.",
                   first="   ", indent="   "), explain, 1)

    _clean_outro(
        f"Trimmed {total:,} value(s) across {len(per_col)} column(s)."
        if total else "No stray spaces found.",
        "df = kami.fix_case(df)   - make 'Texas' and 'TEXAS' the same value",
        explain)
    return df


def fix_case(data: pd.DataFrame, columns=None, style: str = "lower",
             explain: str = "guide") -> pd.DataFrame:
    """Put text into one consistent case, so 'Texas', 'texas' and 'TEXAS' become one value.

    style='lower' (default) - best for matching, grouping and joining
    style='title'           - 'new york' -> 'New York', best for labels people read
    style='upper'           - shouty, but conventional for codes: 'TX', 'USD'

    Example:  df = kami.fix_case(df, style='lower')
    """
    _require_dataframe(data, "kami.fix_case")
    explain = _check_explain(explain)
    if style not in ("lower", "upper", "title"):
        raise ValueError(
            f"style must be 'lower', 'upper' or 'title', but you passed '{style}'.\n"
            "   'lower' is the usual choice for matching and grouping;\n"
            "   'title' for names people will read; 'upper' for codes like 'TX'.")
    df = data.copy()
    cols = _pick_columns(df, columns, "kami.fix_case")

    _clean_intro(
        "FIX CASE",
        f"rewrites text in {len(cols)} column(s) as {style}case.",
        "Capitalisation is invisible to a human reading a chart and decisive "
        "to a computer doing the counting. 'Texas', 'texas' and 'TEXAS' are "
        "three separate categories, so your model learns three weak patterns "
        "instead of one strong one, and your bar chart shows three bars for "
        "one state.",
        explain)

    if style == "lower":
        _say(_wrap("   Why lowercase rather than Title Case? Because this is a "
                   "MATCHING job, not a display job. Lowercase is the safest "
                   "common denominator - 'McDonald' and 'MACDONALD' both "
                   "survive it intact, whereas .title() would turn the first "
                   "into 'Mcdonald' and quietly corrupt the name. Fix case "
                   "for matching now; format for display at the very end.",
                   first="   ", indent="   "), explain, 2)
        _say("", explain, 2)

    fn = {"lower": str.lower, "upper": str.upper, "title": str.title}[style]
    total, per_col = 0, []
    for col in cols:
        s = df[col]
        if not _is_text_series(s):
            continue
        fixed = s.map(lambda x: fn(x) if isinstance(x, str) else x)
        n = int((fixed.ne(s) & s.notna()).sum())
        if n:
            before = int(s.dropna().nunique())
            df[col] = fixed
            after = int(fixed.dropna().nunique())
            per_col.append((col, n, before, after))
            total += n

    merged = 0
    for col, n, before, after in per_col[:15]:
        note = f"   distinct {before:,} -> {after:,}" if after < before else ""
        merged += before - after
        _say(f"      {str(col)[:30]:<30}  {n:>6,} value(s) changed{note}",
             explain, 1)
    if len(per_col) > 15:
        _say(f"      ... and {len(per_col) - 15} more column(s)", explain, 1)

    if merged > 0:
        _say("", explain, 1)
        _say(_wrap(f"   {merged} duplicate categor(ies) just merged into one. "
                   f"Those were the same thing typed differently, and every "
                   f"count you took before now was wrong by that much.",
                   first="   ", indent="   "), explain, 1)

    _clean_outro(
        f"Changed {total:,} value(s) across {len(per_col)} column(s)."
        if total else "Text was already consistently cased.",
        "df = kami.fix_types(df)   - convert text that's really numbers or dates",
        explain)
    return df


def fix_types(data: pd.DataFrame, columns=None,
              explain: str = "guide") -> pd.DataFrame:
    """Convert columns stored as text into what they really are: numbers, or dates.

    Handles '$1,234.50', '45%', '(200)' as negative, and dates in most formats.
    Only converts when nearly every value parses, so it won't wreck a real text column.

    Example:  df = kami.fix_types(df)
    """
    _require_dataframe(data, "kami.fix_types")
    explain = _check_explain(explain)
    df = data.copy()
    cols = _pick_columns(df, columns, "kami.fix_types")

    _clean_intro(
        "FIX TYPES",
        f"checks {len(cols)} text column(s) and converts the ones that are "
        f"really numbers or really dates.",
        "A price stored as '$1,234.50' is text, so you cannot add it, average "
        "it, or model with it - and sorting it puts '$9' after '$10'. Same "
        "for dates: as text you cannot ask for 'last 30 days' or pull the "
        "month out. The type IS the capability.",
        explain)

    to_num, to_date, refused = [], [], []
    for col in cols:
        s = df[col]
        if (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
                or pd.api.types.is_datetime64_any_dtype(s)):
            continue
        non_null = int(s.notna().sum())
        if non_null == 0:
            continue
        frac = _numeric_text_fraction(s)
        if frac >= _NUMERIC_TEXT_MIN:
            as_num = _coerce_numeric_text(s)
            if int(as_num.notna().sum()) >= _NUMERIC_TEXT_MIN * non_null:
                df[col] = as_num
                to_num.append((col, str(as_num.dtype)))
                continue
        elif frac >= 0.5:
            refused.append((col, "number", frac))
        name = str(col).lower()
        hint = any(k in name for k in ("date", "time", "_at", "timestamp"))
        sample = s.dropna()
        if len(sample) > 1000:
            sample = sample.sample(1000, random_state=0)
        rate = float(_safe_to_datetime(sample).notna().mean()) if len(sample) else 0.0
        if hint or rate >= 0.9:
            as_date = _safe_to_datetime(s)
            parsed = int(as_date.notna().sum())
            if parsed >= 0.9 * non_null and (hint or parsed == non_null):
                df[col] = as_date
                to_date.append(col)
            elif rate >= 0.5:
                refused.append((col, "date", rate))

    for col, dt in to_num:
        _say(f"      {str(col)[:30]:<30}  text  ->  {dt}", explain, 1)
    for col in to_date:
        _say(f"      {str(col)[:30]:<30}  text  ->  datetime64[ns]", explain, 1)

    if refused:
        _say("", explain, 1)
        _say(_wrap("   Left alone on purpose - these look part-numeric but "
                   "not enough of the values parse, and a conversion here "
                   "would turn the rest into blanks. Silently destroying data "
                   "is worse than leaving it messy:",
                   first="   ", indent="   "), explain, 1)
        for col, kind, frac in refused[:8]:
            _say(f"      {str(col)[:30]:<30}  only {frac:.0%} look like a "
                 f"{kind}", explain, 1)
        _say(_wrap("   If you're sure, convert it yourself and see what "
                   "breaks:  df['col'] = pd.to_numeric(df['col'], "
                   "errors='coerce')", first="   ", indent="   "), explain, 1)

    n = len(to_num) + len(to_date)
    _clean_outro(
        f"Converted {n} column(s): {len(to_num)} to numbers, {len(to_date)} to dates."
        if n else "No text columns needed converting.",
        "df = kami.drop_empty(df)   - remove rows and columns that are entirely blank",
        explain)
    return df


def drop_empty(data: pd.DataFrame, what: str = "both", explain: str = "guide") -> pd.DataFrame:
    """Remove rows and/or columns that are ENTIRELY blank.

    what='both' (default) | 'rows' | 'columns'
    Only removes the completely empty ones - a row with one value survives.

    Example:  df = kami.drop_empty(df)
    """
    _require_dataframe(data, "kami.drop_empty")
    explain = _check_explain(explain)
    if what not in ("both", "rows", "columns"):
        raise ValueError(
            f"what must be 'both', 'rows' or 'columns', but you passed '{what}'.")
    df = data.copy()
    start = df.shape

    _clean_intro(
        "DROP EMPTY",
        f"removes {'rows and columns' if what == 'both' else what} where "
        f"EVERY value is blank.",
        "A completely empty column carries no information but still gets fed "
        "to your model, encoded, and charted. Completely empty rows are "
        "usually spreadsheet artefacts - a stray return at the bottom of the "
        "file. Note the word 'completely': a row with even one real value is "
        "kept, because deciding what to do about partial gaps is a separate "
        "and much bigger question.",
        explain)

    if what in ("both", "columns"):
        empty_cols = [c for c in df.columns if df[c].isna().all()]
        if empty_cols:
            df = df.drop(columns=empty_cols)
            _say(f"      Dropped {len(empty_cols)} empty column(s): "
                 f"{empty_cols[:8]}", explain, 1)
    if what in ("both", "rows"):
        before = len(df)
        df = df.dropna(how="all")
        if before - len(df):
            _say(f"      Dropped {before - len(df):,} empty row(s).", explain, 1)

    _say("", explain, 1)
    _say(_wrap("   This does NOT touch partly-missing data. For that, run "
               "kami.audit(df) - it reports how much is missing per column "
               "and what your options are, because filling a gap and dropping "
               "the row are very different decisions with different costs.",
               first="   ", indent="   "), explain, 1)

    _clean_outro(
        f"{start[0]:,} rows x {start[1]} columns  ->  "
        f"{df.shape[0]:,} rows x {df.shape[1]} columns",
        "df = kami.drop_duplicates(df)   - remove repeated rows",
        explain)
    return df.reset_index(drop=True)


def drop_duplicates(data: pd.DataFrame, subset=None, keep: str = "first",
                    explain: str = "guide") -> pd.DataFrame:
    """Remove repeated rows.

    subset=['email'] treats rows as duplicates when just those columns match -
    useful when a record has a timestamp that differs but the row is the same thing.

    Example:  df = kami.drop_duplicates(df)
    """
    _require_dataframe(data, "kami.drop_duplicates")
    explain = _check_explain(explain)
    df = data.copy()
    cols = None
    if subset is not None:
        cols = _pick_columns(df, subset, "kami.drop_duplicates", text_only=False)

    _clean_intro(
        "DROP DUPLICATES",
        "removes rows that are exact copies"
        + (f" when looking only at {cols}." if cols else " across every column."),
        "A duplicated row is counted twice in every total and every average, "
        "so it quietly biases your numbers toward whatever it says. In "
        "modelling it is worse than that: the same row can land in both the "
        "training and the testing half, so the model is graded on an answer "
        "it was shown. The score comes out high and means nothing.",
        explain)

    before = len(df)
    n_dupes = int(df.duplicated(subset=cols).sum())

    if n_dupes and explain != "silent":
        dupe_rows = df[df.duplicated(subset=cols, keep=False)]
        _say(f"      {n_dupes:,} duplicate row(s) of {before:,} "
             f"({n_dupes / max(before, 1):.1%}). An example pair:", explain, 1)
        _say("", explain, 1)
        try:
            key = cols or list(df.columns)
            first_group = dupe_rows.groupby(key, dropna=False).head(2).head(2)
            for line in first_group.to_string(max_cols=8).splitlines():
                _say(f"      {line}", explain, 1)
        except Exception:                                        # noqa: BLE001
            pass

    df = df.drop_duplicates(subset=cols, keep=keep).reset_index(drop=True)

    if not cols:
        _say("", explain, 1)
        _say(_wrap("   This only catches EXACT copies. Two rows for the same "
                   "customer that differ by one typo are still two rows. If "
                   "you know which columns identify a record, say so and "
                   "kami will match on those alone:  "
                   "kami.drop_duplicates(df, subset=['email'])",
                   first="   ", indent="   "), explain, 1)

    _clean_outro(
        f"Removed {before - len(df):,} row(s). {before:,} -> {len(df):,}."
        if before != len(df) else "No duplicate rows found.",
        "kami.check_outliers(df)   - look for suspicious extreme values",
        explain)
    return df


def check_outliers(data: pd.DataFrame, columns=None, method: str = "iqr",
                   explain: str = "guide") -> None:
    """REPORT suspiciously extreme values. Deliberately changes nothing.

    method='iqr' (default) - the standard box-plot rule, no assumption about shape
    method='zscore'        - more than 3 standard deviations out; assumes a bell curve

    Example:  kami.check_outliers(df)
    """
    _require_dataframe(data, "kami.check_outliers")
    explain = _check_explain(explain)
    if method not in ("iqr", "zscore"):
        raise ValueError(
            f"method must be 'iqr' or 'zscore', but you passed '{method}'.")
    df = data
    num = [c for c in _pick_columns(df, columns, "kami.check_outliers",
                                    text_only=False)
           if pd.api.types.is_numeric_dtype(df[c])]

    _clean_intro(
        "CHECK OUTLIERS",
        f"reports extreme values in {len(num)} numeric column(s) using the "
        f"{method.upper()} rule. It changes nothing at all.",
        "An outlier is not automatically an error. A house at 12 million "
        "might be a typo, or it might be the most interesting row in your "
        "data. Deleting extremes to make a model look better is one of the "
        "easiest ways to fool yourself, so kami will show you where they are "
        "and refuse to act on your behalf.",
        explain)

    if not num:
        _clean_outro("No numeric columns to check.", None, explain)
        return None

    found = []
    for col in num:
        s = df[col].dropna()
        if len(s) < 10 or s.nunique() < 3:
            continue
        if method == "iqr":
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            if iqr == 0:
                continue
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        else:
            mu, sd = s.mean(), s.std()
            if not sd or np.isnan(sd):
                continue
            lo, hi = mu - 3 * sd, mu + 3 * sd
        mask = (s < lo) | (s > hi)
        n = int(mask.sum())
        if n:
            found.append((col, n, n / len(s), float(s.min()), float(s.max()),
                          float(lo), float(hi)))

    if not found:
        _clean_outro("No extreme values flagged in any numeric column.",
                     "kami.audit(df)   - the full data-quality check", explain)
        return None

    _say(f"      {'column':<22}{'flagged':>9}{'share':>8}   "
         f"{'usual range':>26}", explain, 1)
    _say("      " + "-" * 66, explain, 1)
    for col, n, share, lo_v, hi_v, lo, hi in found:
        _say(f"      {str(col)[:21]:<22}{n:>9,}{share:>8.1%}   "
             f"{_fmt_num(lo):>12} to {_fmt_num(hi):<12}", explain, 1)

    _say("", explain, 1)
    _say(_wrap("   Before touching any of these, ask which one it is:",
               first="   ", indent="   "), explain, 1)
    _say(_wrap("   1. A data-entry error (a weight of 9999) - fix or blank it.",
               first="      ", indent="         "), explain, 1)
    _say(_wrap("   2. A different unit crept in (grams among kilograms) - "
               "convert it.", first="      ", indent="         "), explain, 1)
    _say(_wrap("   3. Real and rare (a genuine mansion) - KEEP IT. This is "
               "usually the answer, and removing it is how you build a model "
               "that has never seen the cases you most need it to get right.",
               first="      ", indent="         "), explain, 1)
    _say("", explain, 1)
    _say(_wrap("   To look at one before deciding:  "
               "df[df['column'] > 500000]", first="   ", indent="   "),
         explain, 1)

    _clean_outro(
        f"Flagged {sum(f[1] for f in found):,} value(s) across "
        f"{len(found)} column(s). Nothing was changed.",
        "kami.audit(df)   - the full data-quality check", explain)
    return None


def _clean_all(data: pd.DataFrame, explain: str = "guide") -> pd.DataFrame:
    """Run every cleaning step in one pass. This is what clean(df, apply=True) calls.

    Kept as one function because the steps share work and the order matters.
    The teaching version is the individual kami.fix_*() functions.
    """
    _require_dataframe(data, "kami.clean")
    explain = _check_explain(explain)
    df = data.copy()
    start_shape = df.shape
    notes = []

    # 1. trim spaces from column names (don't rename - just tidy)
    trimmed = [str(c).strip() for c in df.columns]
    if list(trimmed) != list(df.columns):
        df.columns = trimmed
        notes.append("Trimmed extra spaces from the column names.")

    # 1b. make duplicate column names unique (else df[col] returns several columns)
    if df.columns.duplicated().any():
        seen, new = {}, []
        for c in df.columns:
            if c in seen:
                seen[c] += 1
                new.append(f"{c}_{seen[c]}")
            else:
                seen[c] = 1
                new.append(c)
        df.columns = new
        notes.append("Renamed duplicate column name(s) so each one is unique "
                     "(e.g. 'dup' -> 'dup_2').")

    # 1c. treat common placeholder text ('NA', 'null', '?', '-', ...) as blank
    null_changed = 0
    for col in list(df.columns):
        # was `df[col].dtype != object`, which skipped every column on pandas
        # 3.0 (where text reads as `str`) - so placeholder text was never
        # converted and the step reported success having done nothing.
        if not _is_text_series(df[col]):
            continue
        is_nullish = df[col].map(
            lambda x: isinstance(x, str) and x.strip().lower() in _NULL_TOKENS)
        cnt = int(is_nullish.sum())
        if cnt:
            df[col] = df[col].mask(is_nullish, np.nan)
            null_changed += cnt
    if null_changed:
        notes.append(f"Treated {null_changed:,} placeholder value(s) like 'NA', 'null' "
                     f"and '?' as blank.")

    # 2. per text-like column: strip spaces, then try numbers, then try dates
    to_number, to_date = [], []
    for col in list(df.columns):
        s = df[col]
        if (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
                or pd.api.types.is_datetime64_any_dtype(s)):
            continue
        df[col] = df[col].map(lambda x: x.strip() if isinstance(x, str) else x)
        non_null = int(df[col].notna().sum())
        if non_null == 0:
            continue
        # fast sampled check first; only run the heavier full strip on promising columns
        if _numeric_text_fraction(df[col]) >= _NUMERIC_TEXT_MIN:
            as_num = _coerce_numeric_text(df[col])
            if int(as_num.notna().sum()) >= _NUMERIC_TEXT_MIN * non_null:
                df[col] = as_num
                to_number.append(col)
                continue
        name = str(col).lower()
        hint = any(k in name for k in ("date", "time", "_at", "timestamp"))
        # cheap sampled check before parsing the whole column as dates
        sample = df[col].dropna()
        if len(sample) > 1000:
            sample = sample.sample(1000, random_state=0)
        sample_rate = float(_safe_to_datetime(sample).notna().mean()) if len(sample) else 0.0
        if hint or sample_rate >= 0.9:
            as_date = _safe_to_datetime(df[col])
            parsed = int(as_date.notna().sum())
            if parsed >= 0.9 * non_null and (hint or parsed == non_null):
                df[col] = as_date
                to_date.append(col)
    if to_number:
        notes.append(f"Converted {len(to_number)} text column(s) that were really numbers: {to_number}")
    if to_date:
        notes.append(f"Parsed {len(to_date)} column(s) that were dates stored as text: {to_date}")

    # 2b. turn infinities into blanks (they break models, scaling and charts)
    num_cols = list(df.select_dtypes(include=[np.number]).columns)
    if num_cols:
        inf_count = int(np.isinf(df[num_cols].to_numpy(dtype="float64")).sum())
        if inf_count:
            df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
            notes.append(f"Replaced {inf_count:,} infinite value(s) with blanks "
                         f"(infinity breaks most models and charts).")

    # 3. drop completely empty columns
    empty_cols = [c for c in df.columns if df[c].isna().all()]
    if empty_cols:
        df = df.drop(columns=empty_cols)
        notes.append(f"Dropped {len(empty_cols)} completely empty column(s): {empty_cols}")

    # 4. drop completely empty rows
    before = len(df)
    df = df.dropna(how="all")
    if before - len(df):
        notes.append(f"Dropped {before - len(df):,} completely empty row(s).")

    # 5. drop exact duplicate rows
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    if before - len(df):
        notes.append(f"Removed {before - len(df):,} exact duplicate row(s).")

    _say("Kami is cleaning your data...", explain, 1)
    _say("", explain, 1)
    if not notes:
        _say("   Your data already looks tidy - nothing needed fixing. Nice.", explain, 1)
    else:
        for note in notes:
            _say(_wrap(f"- {note}", first="   ", indent="     "), explain, 1)
    _say("", explain, 1)
    _say(
        _wrap(
            f"Done. Your data went from {start_shape[0]:,} rows x {start_shape[1]} columns "
            f"to {df.shape[0]:,} rows x {df.shape[1]} columns.",
            first="   ", indent="   ",
        ),
        explain, 1,
    )
    _say("   Remember to keep the result:  df = kami.clean(df, apply=True)", explain, 1)
    _say("", explain, 1)
    _say("   Next:  kami.audit(df)       - confirm it's clean now", explain, 1)
    _say("          kami.engineer(df)    - can you build better columns?", explain, 1)
    return df


# What clean() looks for, in the order the steps must run. Each entry is
# (key, detector, headline, the exact command to fix it). The detector returns
# a count; zero means the step is not needed and is never mentioned - a
# checklist of things that are already fine is noise, and noise is what makes
# people stop reading.
def _clean_findings(df: pd.DataFrame) -> list:
    findings = []

    messy_names = [c for c in df.columns
                   if str(c) != str(c).strip()
                   or re.search(r"\s", str(c))
                   or str(c) != str(c).lower()]
    dup_names = int(pd.Index(df.columns).duplicated().sum())
    if messy_names or dup_names:
        bits = []
        if messy_names:
            bits.append(f"{len(messy_names)} column name(s) have spaces or capitals")
        if dup_names:
            bits.append(f"{dup_names} name(s) are repeated")
        findings.append((
            "names", len(messy_names) + dup_names,
            " and ".join(bits),
            "df = kami.fix_column_names(df)",
            f"e.g. {[str(c) for c in messy_names[:3]]}" if messy_names else ""))

    text_cols = [c for c in df.columns if _is_text_series(df[c])]

    tokens = 0
    for c in text_cols:
        tokens += int(df[c].map(
            lambda x: isinstance(x, str)
            and x.strip().lower() in _NULL_TOKENS).sum())
    if tokens:
        findings.append((
            "tokens", tokens,
            f"{tokens:,} value(s) are placeholder text like 'NA', '?' or "
            f"'unknown' rather than real blanks",
            "df = kami.fix_missing_tokens(df)",
            "df.isna() is under-counting your missing data until you fix this"))

    spacey = 0
    for c in text_cols:
        s = df[c]
        spacey += int((s.map(lambda x: re.sub(r"\s+", " ", x).strip()
                             if isinstance(x, str) else x).ne(s)
                       & s.notna()).sum())
    if spacey:
        findings.append((
            "spaces", spacey,
            f"{spacey:,} text value(s) have stray spaces around or inside them",
            "df = kami.fix_spaces(df)",
            "'Texas ' and 'Texas' are counted as two different things"))

    casey = 0
    for c in text_cols:
        s = df[c].dropna()
        s = s[s.map(lambda x: isinstance(x, str))]
        if len(s) and s.str.lower().nunique() < s.nunique():
            casey += s.nunique() - s.str.lower().nunique()
    if casey:
        findings.append((
            "case", casey,
            f"{casey} categor(ies) are the same word typed with different "
            f"capitals",
            "df = kami.fix_case(df, style='lower')",
            "these collapse into one value once the case matches"))

    typey = []
    for c in text_cols:
        s = df[c]
        if int(s.notna().sum()) == 0:
            continue
        if _numeric_text_fraction(s) >= _NUMERIC_TEXT_MIN:
            typey.append(c)
    if typey:
        findings.append((
            "types", len(typey),
            f"{len(typey)} column(s) hold numbers stored as text: {typey[:4]}",
            "df = kami.fix_types(df)",
            "you cannot average, sort or model a number that is really text"))

    empty_c = [c for c in df.columns if df[c].isna().all()]
    empty_r = int(df.isna().all(axis=1).sum())
    if empty_c or empty_r:
        findings.append((
            "empty", len(empty_c) + empty_r,
            f"{len(empty_c)} completely empty column(s) and {empty_r:,} "
            f"completely empty row(s)",
            "df = kami.drop_empty(df)",
            ""))

    dupes = int(df.duplicated().sum())
    if dupes:
        findings.append((
            "dupes", dupes,
            f"{dupes:,} row(s) are exact duplicates ({dupes / max(len(df), 1):.1%})",
            "df = kami.drop_duplicates(df)",
            "duplicates inflate every average and can leak into your test set"))

    return findings


def clean(data: pd.DataFrame, apply: bool = False,
          explain: str = "guide") -> pd.DataFrame:
    """Show what needs cleaning and name the exact command for each fix.

    By default this CHANGES NOTHING - it reports, so you can run the steps
    yourself and watch what each one does. Not every dataset needs every step,
    and only the ones yours actually needs are listed.

        kami.clean(df)              # tell me what's wrong (changes nothing)
        df = kami.clean(df, apply=True)   # just fix it all

    Example:  kami.clean(df)
    """
    _require_dataframe(data, "kami.clean")
    explain = _check_explain(explain)

    if apply:
        return _clean_all(data, explain=explain)

    findings = _clean_findings(data)

    _say("", explain, 1)
    _say("   WHAT NEEDS CLEANING", explain, 1)
    _say("   " + "=" * 62, explain, 1)

    if not findings:
        _say(_wrap("   Nothing to fix. No stray spaces, no placeholder text, "
                   "no mixed capitals, no duplicate rows, no empty rows or "
                   "columns, and every column is already the type it should "
                   "be. That is unusual and worth enjoying.",
                   first="   ", indent="   "), explain, 1)
        _say("", explain, 1)
        _say("   Next:  kami.audit(df, target='...')   - now check whether you "
             "can TRUST it", explain, 1)
        _say("", explain, 1)
        return data

    _say(_wrap(f"   {len(findings)} thing(s) worth fixing. Run them in this "
               f"order - it matters, because two rows reading 'Texas ' and "
               f"'texas' are not duplicates until the spaces and the case "
               f"are fixed.", first="   ", indent="   "), explain, 1)
    _say("", explain, 1)

    for i, (_key, _n, headline, command, note) in enumerate(findings, 1):
        _say(_wrap(f"   {i}. {headline}", first="   ", indent="      "), explain, 1)
        _say(f"         {command}", explain, 1)
        if note:
            _say(_wrap(f"      {note}", first="      ", indent="      "),
                 explain, 2)
        _say("", explain, 1)

    _say("   " + "-" * 62, explain, 1)
    _say(_wrap("   Your data has NOT been changed. Each command above returns "
               "a new table, so assign it back as shown and run the next one "
               "on the result.", first="   ", indent="   "), explain, 1)
    _say("", explain, 1)
    _say("   In a hurry?  df = kami.clean(df, apply=True)   - does all "
         f"{len(findings)} at once", explain, 1)
    _say("", explain, 1)
    _say("   Then:  kami.check_outliers(df)      - extreme values (reports only)",
         explain, 1)
    _say("          kami.audit(df, target='...') - can you trust the result?",
         explain, 1)
    _say("", explain, 1)
    return data


# ======================================================================
# SCORECARDS BEYOND ACCURACY
# One number never tells the whole story. On lopsided data ("99% of emails
# aren't spam") a model can score 99% accuracy by never spotting spam at all -
# so kami works out the metrics that actually reveal that, and teaches the
# difference. Everything here is computed from the SAME held-out rows train()
# already scored on, so nothing is re-fitted and nothing leaks.
# ======================================================================

# label -> (key, "higher is better?", plain-English meaning)
_METRIC_HELP = {
    "accuracy":  "how often it was right overall",
    "precision": "when it said yes, how often it was right",
    "recall":    "of all the real yeses, how many it caught",
    "f1":        "precision and recall balanced into one number",
    "roc_auc":   "how well it separates the classes, across every cut-off",
    "r2":        "how much of the variation it explains",
    "mae":       "average miss, in your target's own units",
    "rmse":      "like MAE but punishes big misses harder",
}

# metrics where a SMALLER number is better (everything else: bigger is better)
_LOWER_IS_BETTER = {"mae", "rmse"}

# Metrics where a score of exactly 0 means "found nothing at all" rather than
# "did badly". F1, precision and recall are all built from true positives, so
# zero means there weren't any - the model never once identified the thing it
# was asked to find. Accuracy is deliberately NOT in here: 0% accuracy is
# pathological rather than the ordinary failure this guards against, and R2 = 0
# ("no better than the mean") already has its own message further down.
_ZERO_MEANS_NOTHING_FOUND = {"f1", "precision", "recall"}


def _extra_metrics(result) -> dict:
    """Work out the fuller metric set for one trained result.

    Uses the held-out actual/predicted values the result already carries, so this
    is honest (never scored on training rows) and costs no extra fitting.
    Returns {} if the result kept no evaluation data.
    """
    actual, pred = result._eval_actual, result._eval_pred
    if actual is None or pred is None or len(actual) == 0:
        return {}

    out = {}
    if result.task == "classification":
        classes = list(pd.unique(np.asarray(actual)))
        n_classes = len(classes)
        out["accuracy"] = float(accuracy_score(actual, pred))
        # 'binary' averaging only makes sense with exactly 2 classes; with more,
        # weighted averaging keeps every class represented in proportion.
        # Careful: 'binary' also needs to know which label counts as "yes", and it
        # assumes 1. With labels like 'yes'/'no' or 'spam'/'ham' that raises, so we
        # name the positive label explicitly and fall back to weighted if unsure.
        attempts = []
        if n_classes == 2:
            if set(classes) <= {0, 1, True, False}:
                attempts.append({"average": "binary"})
            else:
                pos = sorted(classes, key=lambda c: str(c))[-1]   # stable, predictable
                attempts.append({"average": "binary", "pos_label": pos})
        attempts.append({"average": "weighted"})
        for kw in attempts:
            try:
                kw = dict(kw, zero_division=0)
                out["precision"] = float(precision_score(actual, pred, **kw))
                out["recall"] = float(recall_score(actual, pred, **kw))
                out["f1"] = float(f1_score(actual, pred, **kw))
                break
            except Exception:
                continue
        # ROC AUC needs probabilities, and only some models provide them
        proba = getattr(result, "_eval_proba", None)
        if proba is not None:
            proba = np.asarray(proba)
            try:
                if n_classes == 2 and proba.ndim == 2 and proba.shape[1] == 2:
                    # column 1 of predict_proba belongs to classes_[1], so that's the
                    # label we must tell roc_auc_score to treat as the positive one
                    known = list(getattr(result.raw, "classes_", []))
                    if len(known) == 2:
                        try:
                            out["roc_auc"] = float(
                                roc_auc_score(actual, proba[:, 1], pos_label=known[1])
                            )
                        except TypeError:      # very old sklearn: no pos_label here
                            out["roc_auc"] = float(roc_auc_score(actual, proba[:, 1]))
                    else:
                        out["roc_auc"] = float(roc_auc_score(actual, proba[:, 1]))
                else:
                    out["roc_auc"] = float(
                        roc_auc_score(actual, proba, multi_class="ovr", average="weighted")
                    )
            except Exception:
                pass
    else:
        out["r2"] = float(r2_score(actual, pred))
        out["mae"] = float(mean_absolute_error(actual, pred))
        out["rmse"] = float(np.sqrt(mean_squared_error(actual, pred)))
    return out


def _fmt_metric(key: str, value) -> str:
    """Format one metric for display: rates as percentages, errors in real units."""
    if value is None:
        return "-"
    if key in ("accuracy", "precision", "recall", "f1"):
        return f"{value:.1%}"
    if key in ("r2", "roc_auc"):
        return f"{value:.3f}"
    return _fmt_num(round(float(value), 3))


def _show_table(headers, rows, title: str, explain: str = "guide") -> None:
    """Print a multi-column table (the scorecard's wider cousin).

    _show_scorecard handles label/value pairs; this handles a real grid, which is
    what a several-models-by-several-metrics comparison needs.
    """
    if _LEVELS.get(explain, 1) < 1:
        return
    if _in_jupyter():
        try:
            from IPython.display import display
            display(pd.DataFrame(rows, columns=headers).set_index(headers[0]))
            return
        except Exception:
            pass
    cells = [[str(h) for h in headers]] + [[str(c) for c in r] for r in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    def line(cs):
        # first column left-aligned (names), the numbers right-aligned
        parts = [cs[0].ljust(widths[0])]
        parts += [cs[i].rjust(widths[i]) for i in range(1, len(cs))]
        return "  ".join(parts)
    body = [line(cells[0]), "  ".join("-" * w for w in widths)]
    body += [line(c) for c in cells[1:]]
    inner = max([len(title)] + [len(b) for b in body])
    bar = "   +" + "-" * (inner + 2) + "+"
    out = [bar, f"   | {title.ljust(inner)} |", bar]
    out += [f"   | {b.ljust(inner)} |" for b in body]
    out.append(bar)
    _emit("\n".join(out))


# ======================================================================
# MODEL BAKEOFF  -  kami.bakeoff(df, target='...')
# Train several beginner-friendly models on the same data, rank them, name a
# winner, and explain why it likely won. Reuses train() for every candidate, so
# they all get identical preprocessing and the same train/test split.
# ======================================================================

_BAKEOFF_MODELS = {
    "regression": [
        "LinearRegression", "Ridge", "Lasso", "KNeighborsRegressor",
        "DecisionTreeRegressor", "RandomForestRegressor", "GradientBoostingRegressor",
    ],
    "classification": [
        "LogisticRegression", "GaussianNB", "KNeighborsClassifier",
        "DecisionTreeClassifier", "RandomForestClassifier", "GradientBoostingClassifier",
    ],
}

# Above this many rows, use scikit-learn's histogram-based boosting instead of the
# plain kind. It buckets each number column into bins first, so it trains in a
# fraction of the time on big tables (and handles blanks natively). On small
# tables the plain version is just as fast, so there's nothing to gain by
# switching - which is why this is size-aware instead of always-on.
_BIG_TABLE_ROWS = 10_000

_FAST_BOOSTING = {
    "GradientBoostingRegressor": "HistGradientBoostingRegressor",
    "GradientBoostingClassifier": "HistGradientBoostingClassifier",
}


def _pick_boosting(candidates, n_rows):
    """Swap in the histogram-based booster when the table is big enough to benefit.

    Returns (models_to_race, note_or_None).
    """
    if n_rows < _BIG_TABLE_ROWS:
        return list(candidates), None
    swapped = [_FAST_BOOSTING.get(c, c) for c in candidates]
    if swapped == list(candidates):
        return swapped, None
    return swapped, (
        f"You've got {n_rows:,} rows, so I'm racing HistGradientBoosting instead of the "
        "plain one - it bins the numbers first and trains far quicker on tables this "
        "size, usually scoring the same or better."
    )


def _bakeoff_why(name: str) -> str:
    """A plain-English, honest guess at why a given model family tends to win."""
    n = name.lower()
    if "randomforest" in n or "gradientboosting" in n:
        return ("Ensemble tree models like this usually win because they pick up non-linear "
                "patterns and interactions between columns on their own, handle mixed "
                "numeric/text data well, and resist overfitting - all without tuning.")
    if "linear" in n or "ridge" in n or "lasso" in n or "logistic" in n:
        return ("A linear model winning often means the relationship in your data is close to "
                "a straight line - when the pattern is simple, simple models can beat complex "
                "ones.")
    if "kneighbors" in n:
        return ("K-Nearest-Neighbors winning suggests rows with similar feature values tend to "
                "have similar answers - a 'look at the closest examples' pattern.")
    if "decisiontree" in n:
        return ("A single decision tree winning suggests your data splits cleanly on a few key "
                "thresholds.")
    if "gaussiannb" in n or "naive" in n:
        return ("Naive Bayes winning can happen when the columns are fairly independent of one "
                "another.")
    return "It simply scored highest on the held-out test data."


# What each family gives up or gains besides raw score. Score is never the whole
# decision: a model you can explain to your boss may beat one that's 0.4% better.
_BAKEOFF_TRADEOFF = {
    "linearregression": "easy to interpret - each column gets one clear coefficient",
    "logisticregression": "easy to interpret and fast, and it gives calibrated probabilities",
    "ridge": "like linear regression but steadier when columns overlap",
    "lasso": "interpretable, and it zeroes out columns it finds useless",
    "decisiontreeclassifier": "readable as a flowchart of yes/no questions",
    "decisiontreeregressor": "readable as a flowchart of yes/no questions",
    "randomforestclassifier": "strong with no tuning, but harder to explain than one tree",
    "randomforestregressor": "strong with no tuning, but harder to explain than one tree",
    "gradientboostingclassifier": "often the most accurate, but slower to train",
    "gradientboostingregressor": "often the most accurate, but slower to train",
    "histgradientboostingclassifier": "boosting's accuracy at a fraction of the training time",
    "histgradientboostingregressor": "boosting's accuracy at a fraction of the training time",
    "kneighborsclassifier": "no real training step, but slows down as data grows",
    "kneighborsregressor": "no real training step, but slows down as data grows",
    "gaussiannb": "extremely fast, but it assumes the columns are independent",
    "svc": "good on smaller, clean data, but slow to train and hard to interpret",
    "svr": "good on smaller, clean data, but slow to train and hard to interpret",
}


def _bakeoff_tradeoff(name: str) -> str:
    """One honest line on what a model family costs you besides accuracy."""
    return _BAKEOFF_TRADEOFF.get(name.lower(), "")


# How readable a model is to a human, 1 (opaque) to 5 (you can read the rule
# itself). This is a JUDGEMENT, not a measurement - there is no agreed metric
# for interpretability. It is here because "can I explain this to my boss, or
# to a regulator?" is a real constraint on which model you ship, and scoring it
# lets that constraint sit in a table next to accuracy instead of living only
# in your head. Disagree with a number? Override it; it's your call to make.
_BAKEOFF_INTERPRETABILITY = {
    "linearregression": 5,
    "logisticregression": 5,
    "ridge": 5,
    "lasso": 5,
    "decisiontreeclassifier": 4,
    "decisiontreeregressor": 4,
    "gaussiannb": 4,
    "kneighborsclassifier": 3,
    "kneighborsregressor": 3,
    "randomforestclassifier": 2,
    "randomforestregressor": 2,
    "gradientboostingclassifier": 1,
    "gradientboostingregressor": 1,
    "histgradientboostingclassifier": 1,
    "histgradientboostingregressor": 1,
    "svc": 1,
    "svr": 1,
}


def _bakeoff_interpretability(name: str) -> int:
    """1-5 readability score for a model family. 3 (middling) if unknown, so an
    unrecognised model is never silently flattered or punished."""
    return _BAKEOFF_INTERPRETABILITY.get(name.lower(), 3)


# ===========================================================================
#  THE WORKFLOW SPINE
#
#  eda / engineer / evaluate / explain exist so every stage of real analysis
#  has a NAME. The capability was already scattered across quickplot,
#  heatmap, plot_predictions, feature_importance and whatif - but a function
#  nobody can find is a function that does not exist, which is exactly how a
#  user ended up believing kami had no way to clean data when clean() had
#  been there all along.
#
#  Each one answers a single question and ends by pointing at the next.
# ===========================================================================

def eda(data=_OMITTED, target: str | None = None, charts: bool = True,
        explain: str = "guide") -> None:
    """What patterns are in my data? (CISSP of data science: the E in EDA.)

    Exploratory Data Analysis. look() tells you what you HAVE; this tells you
    what it's DOING - which columns move with your target, which are skewed,
    which barely vary, and which move together.

    Insights first, charts second. Six histograms don't tell a beginner
    anything; "school_rating barely moves, and sqft explains most of price"
    does.

    Example:  kami.eda(df, target='price')
    """
    data = _resolve_df(data, "eda")
    _require_dataframe(data, "eda")
    explain = _check_explain(explain)
    if target is not None and target not in data.columns:
        raise ValueError(f"There's no column called '{target}'.\n"
                         f"   Your columns are: {list(data.columns)}")

    _emit("")
    _emit(f"   EXPLORING YOUR DATA  -  {len(data):,} rows, {data.shape[1]} columns")
    _emit("   " + "=" * 62)

    num = data.select_dtypes(include="number")
    findings = []

    # ---- what relates to the target ------------------------------------
    if target and target in num.columns:
        y = num[target]
        rel = []
        for c in num.columns:
            if c == target:
                continue
            r = num[c].corr(y)
            if pd.notna(r):
                rel.append((c, float(r)))
        rel.sort(key=lambda t: -abs(t[1]))
        if rel:
            _emit("")
            _emit(f"   WHAT MOVES WITH '{target}'")
            _emit("   " + "-" * 62)
            pairs = []
            for c, r in rel[:10]:
                strength = ("very strong" if abs(r) >= .8 else
                            "strong" if abs(r) >= .6 else
                            "moderate" if abs(r) >= .4 else
                            "weak" if abs(r) >= .2 else "almost none")
                direction = "higher together" if r > 0 else "opposite ways"
                pairs.append((c, f"{strength} ({r:+.2f}) - moves {direction}"))
            _show_scorecard(pairs, "guide", title="")
            _say(_wrap(
                "   This is CORRELATION, not cause. Two columns can move "
                "together because one drives the other, because something "
                "else drives both, or by coincidence. It tells you where to "
                "look, not what's true.",
                first="   ", indent="   "), explain, 1)
            weak = [c for c, r in rel if abs(r) < 0.1]
            if weak:
                findings.append(
                    f"{len(weak)} column(s) barely move with '{target}' at all "
                    f"({', '.join(weak[:4])}{'...' if len(weak) > 4 else ''}). "
                    f"They may still matter in combination, so don't drop them "
                    f"on this alone.")
    elif target:
        # categorical target - compare group sizes instead
        counts = data[target].value_counts()
        _emit("")
        _emit(f"   HOW '{target}' IS SPLIT")
        _emit("   " + "-" * 62)
        _show_scorecard([(str(k), f"{v:,} rows ({v/len(data):.0%})")
                         for k, v in counts.head(10).items()], "guide", title="")
        top = counts.iloc[0] / len(data)
        if top >= 0.9:
            findings.append(
                f"'{target}' is {top:.0%} one answer. Accuracy will look "
                f"excellent for a model that learns nothing - judge it against "
                f"that number and prefer f1.")

    # ---- shape of the numbers -------------------------------------------
    skewed = []
    flat = []
    for c in num.columns:
        s = num[c].dropna()
        if len(s) < 10 or s.nunique() < 3:
            continue
        try:
            sk = float(s.skew())
        except Exception:                                    # noqa: BLE001
            continue
        if abs(sk) >= 1.5:
            skewed.append((c, sk))
        if s.std() and abs(s.std() / (s.mean() or 1)) < 0.01:
            flat.append(c)

    if skewed:
        names = ", ".join(f"{c}" for c, _ in skewed[:5])
        findings.append(
            f"{len(skewed)} column(s) are heavily lopsided ({names}) - most "
            f"values bunched at one end with a long tail. Trees don't mind. "
            f"Linear models and anything distance-based often do better if you "
            f"take a log of them first.")
    if flat:
        findings.append(
            f"{len(flat)} column(s) barely vary at all ({', '.join(flat[:4])}). "
            f"A column that's nearly the same everywhere can't explain "
            f"differences in anything.")

    # ---- columns that move together --------------------------------------
    feats = data.drop(columns=[target]) if (target and target in data.columns) else data
    pairs = _find_correlated_pairs(feats)
    if pairs:
        a, b, r = pairs[0]
        findings.append(
            f"'{a}' and '{b}' move together (r = {r:.2f})"
            + (f", plus {len(pairs) - 1} other pair(s)" if len(pairs) > 1 else "")
            + ". They're telling you the same thing twice. Predictions stay "
              "fine, but you won't be able to tell which one matters.")

    # ---- say it -----------------------------------------------------------
    if findings:
        _emit("")
        _emit("   WHAT STANDS OUT")
        _emit("   " + "-" * 62)
        for f in findings:
            _emit(_wrap(f"   * {f}", first="   ", indent="     "))
    else:
        _emit("")
        _emit(_wrap("   Nothing unusual jumps out - no heavy skew, no dead "
                    "columns, no columns doubling each other up.",
                    first="   ", indent="   "))

    if charts:
        _emit("")
        try:
            quickplot(data)
            if num.shape[1] >= 2:
                heatmap(data, notes=False)
        except Exception as e:                               # noqa: BLE001
            _emit(f"   (charts skipped: {e})")

    _emit("")
    _emit("   " + "=" * 62)
    _emit("   Next:  kami.audit(df"
          + (f", target='{target}')" if target else ")")
          + "    -  can you trust this data?")
    _emit("")
    return None


def engineer(data=_OMITTED, target: str | None = None, apply: bool = False,
             build=None, explain: str = "guide"):
    """Can I build better columns than the ones I was given?

    SUGGESTS features and explains why. Creates nothing unless you ask:

        kami.engineer(df, target='price')              # just the ideas
        df = kami.engineer(df, target='price', build=[1])     # only idea 1
        df = kami.engineer(df, target='price', build=[1, 3])  # ideas 1 and 3
        df = kami.engineer(df, target='price', apply=True)    # all of them

    Feature engineering is the part of this job where knowing the subject
    beats knowing the tools. A person who understands houses will invent
    price-per-square-foot in a second; no library will guess it. So this
    proposes the mechanical ones and is honest that the good ideas are yours.

    Returns the DataFrame - unchanged unless you pass build= or apply=True.

    Example:  df = kami.engineer(df, target='price', build=[1])
    """
    data = _resolve_df(data, "engineer")
    _require_dataframe(data, "engineer")
    explain = _check_explain(explain)
    if build is not None:
        if isinstance(build, int):
            build = [build]
        try:
            build = [int(b) for b in build]
        except (TypeError, ValueError):
            raise ValueError(
                "build= takes the NUMBER(S) shown next to each idea, e.g. "
                "build=[1] or build=[1, 3].\n"
                f"   You passed: {build!r}") from None
    if target is not None and target not in data.columns:
        raise ValueError(f"There's no column called '{target}'.\n"
                         f"   Your columns are: {list(data.columns)}")

    df = data.copy()
    ideas = []          # (title, why, maker or None)

    # --- dates hide several columns inside one ---------------------------
    date_cols = []
    for c in df.columns:
        if c == target:
            continue
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            date_cols.append(c)
        elif not pd.api.types.is_numeric_dtype(df[c]):
            parsed = _safe_to_datetime(df[c])
            if parsed is not None and parsed.notna().mean() > 0.8:
                date_cols.append(c)
    for c in date_cols:
        ideas.append((
            f"Split '{c}' into year / month / day-of-week",
            "A date is several facts wearing one hat. A model can't use "
            "'2026-08-04', but it can absolutely use 'Monday' or 'August'. "
            "Seasonality and weekday effects only become visible once you "
            "separate them out.",
            ("date", c)))

    # --- ratios: a per-unit figure often beats two raw ones --------------
    num = [c for c in df.select_dtypes(include="number").columns if c != target]
    size_like = [c for c in num if any(h in str(c).lower() for h in
                 ("sqft", "size", "area", "count", "qty", "quantity",
                  "rooms", "hours", "units", "population", "weight"))]
    amount_like = [c for c in num if any(h in str(c).lower() for h in
                   ("price", "cost", "amount", "total", "revenue", "salary",
                    "spend", "value", "income"))]
    for a in amount_like:
        for s in size_like:
            if a == s or a == target:
                continue
            ideas.append((
                f"'{a}' per '{s}'",
                f"A total and a size together often hide the more useful "
                f"number: the rate. Two houses at 500,000 aren't comparable "
                f"until you know one is twice the size. This is usually the "
                f"single most valuable feature you can add.",
                ("ratio", (a, s))))

    # The most obvious rate is often the one you must NOT build. If the target
    # itself is the amount, "price per sqft" leaks the answer straight into
    # the features - and it is the first thing a beginner reaches for, because
    # it genuinely is the right feature in every context except this one.
    # Silently offering nothing teaches nothing; saying why is the lesson.
    if target and size_like and any(
            h in str(target).lower() for h in
            ("price", "cost", "amount", "total", "revenue", "salary",
             "spend", "value", "income")):
        s = size_like[0]
        ideas.append((
            f"'{target}' per '{s}'  -  DO NOT BUILD THIS",
            f"It is the natural feature to reach for, and here it is poison. "
            f"'{target}' is what you're trying to predict, so a column "
            f"containing it hands the model the answer. You would see a "
            f"near-perfect score and a model that fails completely on real "
            f"data, because at prediction time you won't have '{target}' to "
            f"divide with. Build rates from other columns, never from the "
            f"target.",
            None))

    # --- counts of things, made comparable -------------------------------
    if target and target in df.columns and len(num) >= 2:
        ideas.append((
            "Totals and differences between related columns",
            "If two columns measure parts of the same thing, their sum or "
            "gap is often more meaningful than either alone - bedrooms plus "
            "bathrooms as 'total rooms', or two dates as 'days between'. "
            "Which pairs make sense is something you know and kami doesn't.",
            None))

    # ---- report ----------------------------------------------------------
    _emit("")
    _emit("   FEATURE IDEAS")
    _emit("   " + "=" * 62)

    if not ideas:
        _emit(_wrap("   Nothing mechanical to suggest - no dates to split, no "
                    "obvious rate to compute. That doesn't mean there's "
                    "nothing to build, only that the next idea has to come "
                    "from knowing what this data is about.",
                    first="   ", indent="   "))
        _emit("")
        return df

    buildable = [i for i in ideas if i[2] is not None]
    for i, (title, why, maker) in enumerate(ideas, 1):
        tag = "" if maker else "   (yours to make - kami can't guess this)"
        _emit(f"   {i}. {title}{tag}")
        _say(_wrap(f"      {why}", first="      ", indent="      "), explain, 1)

    _emit("")
    _say(_wrap(
        "   A warning worth more than any of the above: a feature built from "
        "something you only know AFTER the answer is leakage. 'Days until "
        "sold' predicts whether a house sold beautifully, and is useless the "
        "moment you need it. Before adding a column, ask whether you'd have "
        "it at the moment you need the prediction.",
        first="   ", indent="   "), explain, 1)

    if not apply and build is None:
        _emit("")
        if buildable:
            nums = [i for i, idea in enumerate(ideas, 1) if idea[2] is not None]
            _emit(f"   {len(buildable)} of these can be built for you: "
                  f"number(s) {nums}")
            _emit("")
            _emit("   Pick the ones you want - you do not have to take them all:")
            tgt = f", target='{target}'" if target else ""
            _emit(f"       df = kami.engineer(df{tgt}, build={nums[:1]})"
                  f"        # just that one")
            if len(nums) > 1:
                _emit(f"       df = kami.engineer(df{tgt}, build={nums[:2]})"
                      f"     # those two")
            _emit(f"       df = kami.engineer(df{tgt}, apply=True)"
                  f"      # all {len(buildable)}")
            _emit("")
            _emit(_wrap("   Building one at a time is the better habit: train, "
                        "check whether the score actually moved, keep it only "
                        "if it did. A feature that changes nothing is a column "
                        "you now have to maintain forever.",
                        first="   ", indent="   "))
        else:
            _emit(_wrap(
                "   None of these can be built automatically - they all need "
                "a judgement kami isn't in a position to make. That is the "
                "normal case, and it is where your knowledge of the subject "
                "beats any library.", first="   ", indent="   "))
        _emit("")
        return df

    # ---- build the ones that were asked for ------------------------------
    if build is not None:
        valid_nums = [i for i, idea in enumerate(ideas, 1) if idea[2] is not None]
        bad = [b for b in build if b not in valid_nums]
        if bad:
            unbuildable = [b for b in bad if 1 <= b <= len(ideas)]
            msg = (f"Can't build idea number {bad} - "
                   f"the ones kami can build are {valid_nums}.")
            if unbuildable:
                msg += (f"\n   Number {unbuildable} is marked "
                        f"'yours to make' precisely because it needs a "
                        f"judgement about your subject that kami can't make "
                        f"for you.")
            raise ValueError(msg)
        chosen = [ideas[b - 1] for b in build]
        _emit("")
        _emit(f"   Building {len(chosen)} of {len(buildable)} idea(s): "
              f"{sorted(build)}")
    else:
        chosen = buildable

    made = []
    for title, why, maker in chosen:
        kind, arg = maker
        try:
            if kind == "date":
                parsed = (df[arg] if pd.api.types.is_datetime64_any_dtype(df[arg])
                          else _safe_to_datetime(df[arg]))
                if parsed is None:
                    continue
                df[f"{arg}_year"] = parsed.dt.year
                df[f"{arg}_month"] = parsed.dt.month
                df[f"{arg}_dayofweek"] = parsed.dt.dayofweek
                made += [f"{arg}_year", f"{arg}_month", f"{arg}_dayofweek"]
            elif kind == "ratio":
                a, s = arg
                denom = df[s].replace(0, np.nan)
                name = f"{a}_per_{s}"
                df[name] = df[a] / denom
                made.append(name)
        except Exception:                                    # noqa: BLE001
            continue

    _emit("")
    if made:
        _emit(f"   Built {len(made)} new column(s): {', '.join(made)}")
        _say(_wrap(
            "   Your original DataFrame wasn't touched - this is a new one, so "
            "keep the result. Now re-run kami.train() and compare the score. "
            "A feature that doesn't move the number isn't earning its place.",
            first="   ", indent="   "), explain, 1)
    else:
        _emit("   Nothing could be built safely from these columns.")
    _emit("")
    return df


def evaluate(result, charts: bool = True, explain: str = "guide") -> None:
    """How good is my model, really?

    Puts the score next to what it means: the error in the units you actually
    care about, what you'd get by not modelling at all, and how much to trust
    the number given how much data it was judged on.

    Example:  kami.evaluate(result)
    """
    if not isinstance(result, KamiResult):
        raise ValueError("kami.evaluate() expects the result from kami.train().")
    explain = _check_explain(explain)

    _emit("")
    _emit(f"   HOW GOOD IS IT?  -  {result.model_name} predicting "
          f"'{result.target}'")
    _emit("   " + "=" * 62)

    actual = np.asarray(result._eval_actual)
    pred = np.asarray(result._eval_pred)
    rows = []

    if result.task == "regression":
        from sklearn.metrics import mean_absolute_error, r2_score
        mae = float(mean_absolute_error(actual, pred))
        baseline = float(np.std(actual.astype(float)))
        rows = [
            ("R2 (share of the variation explained)", f"{result.score:.3f}"),
            ("RMSE (typical error, punishes big misses)",
             f"{result.rmse:,.2f}" if result.rmse else "-"),
            ("MAE (typical error, treats all misses equally)", f"{mae:,.2f}"),
            ("Always guessing the average would miss by", f"{baseline:,.2f}"),
        ]
        _show_scorecard(rows, "guide", title="")
        if baseline > 0 and result.rmse:
            closer = 1 - (result.rmse / baseline)
            _emit(_wrap(
                f"   In plain terms: guess the average and you'd be out by "
                f"about {baseline:,.0f}. This model is out by about "
                f"{result.rmse:,.0f} - "
                + (f"{closer:.0%} closer." if closer > 0.005 else
                   "no better. It hasn't found anything usable."),
                first="   ", indent="   "))
        _say(_wrap(
            "   RMSE and MAE both measure typical error. RMSE squares the "
            "misses first, so a few big failures hurt it far more. If RMSE is "
            "much larger than MAE, you have outliers the model handles badly.",
            first="   ", indent="   "), explain, 1)
    else:
        from sklearn.metrics import (accuracy_score, f1_score,
                                     precision_score, recall_score)
        labels = list(pd.Series(actual).dropna().unique())
        rare = (pd.Series(actual).value_counts().index[-1]
                if len(labels) == 2 else None)
        rows = [("Accuracy (how often it's right)", f"{result.score:.1%}")]
        if result.baseline:
            rows.append(("Always guessing the most common answer",
                         f"{result.baseline:.1%}"))
        if rare is not None:
            kw = dict(average="binary", pos_label=rare, zero_division=0)
            rows += [
                (f"Precision (when it says '{rare}', how often right)",
                 f"{precision_score(actual, pred, **kw):.1%}"),
                (f"Recall (of all real '{rare}', how many it caught)",
                 f"{recall_score(actual, pred, **kw):.1%}"),
                ("F1 (precision and recall balanced)",
                 f"{f1_score(actual, pred, **kw):.1%}"),
            ]
        _show_scorecard(rows, "guide", title="")
        if result.baseline and result.score <= result.baseline + 0.02:
            _emit(_wrap(
                f"   CAREFUL - {result.score:.0%} accuracy sounds good until "
                f"you notice that always guessing the most common answer "
                f"scores {result.baseline:.0%}. This model has learned little "
                f"or nothing.",
                first="   ", indent="   "))
        _say(_wrap(
            "   Precision and recall pull against each other. Catching every "
            "real case means flagging some that aren't; never crying wolf "
            "means missing some. Which mistake costs you more is a decision "
            "about your problem, not a property of the model.",
            first="   ", indent="   "), explain, 1)

    if result.confidence:
        _emit("")
        _emit(_wrap(f"   Confidence: {result.confidence} "
                    f"({result.confidence_reason})",
                    first="   ", indent="   "))

    if charts:
        try:
            plot_predictions(result, notes=False)
        except Exception as e:                               # noqa: BLE001
            _emit(f"   (chart skipped: {e})")

    _emit("")
    _emit("   " + "=" * 62)
    _emit("   Next:  kami.explain(result)    -  WHY did it predict that?")
    _emit("")
    return None


def explain(result, top: int = 15, charts: bool = True) -> None:
    """Why did the model predict what it predicted?

    Which columns it leaned on, how much to trust that ranking, and how to
    test a single column's effect by hand.

    Example:  kami.explain(result)
    """
    if not isinstance(result, KamiResult):
        raise ValueError("kami.explain() expects the result from kami.train().")

    _emit("")
    _emit(f"   WHY IT PREDICTED WHAT IT DID  -  '{result.target}'")
    _emit("   " + "=" * 62)

    try:
        feature_importance(result, top=top, chart=charts)
    except ValueError as e:
        # feature_importance refuses some models on purpose. Passing that
        # refusal through intact is the point - it explains itself.
        _emit("")
        _emit(_wrap(f"   {e}", first="   ", indent="   "))

    _emit("")
    _emit(_wrap(
        "   Importance says which columns the model USED. It does not say "
        "what would happen if you changed one. For that, hold everything "
        "else still and move a single column:",
        first="   ", indent="   "))
    if result.input_columns:
        col = result.input_columns[0]
        _emit(f"       row = result.example_row()")
        _emit(f"       kami.whatif(result, row, feature='{col}')")
    _emit("")
    _emit("   " + "=" * 62)
    _emit("   Next:  kami.predict(result, new_row)   -  use it on new data")
    _emit("")
    return None


def bakeoff(data: pd.DataFrame, target: str = None, explain: str = "guide",
            missing: str = "fill", ignore=None, rank_by: str = "auto",
            medals: bool = True, models: str = "default"):
    """Train several beginner-friendly models on your data and rank them best-first.

    Shows a full metric table (not just one number), names a winner, explains why it
    likely won, and points out when the runner-up may be the smarter pick. The winning
    model is returned ready to use:
        champ = kami.bakeoff(df, target='price'); champ.predict(...)

    rank_by  which metric decides the winner. 'auto' (default) uses accuracy for
             classification and R2 for regression - but switches to 'f1' by itself when
             your categories are lopsided, because accuracy lies on imbalanced data.
             Or name one: 'accuracy', 'precision', 'recall', 'f1', 'roc_auc',
             'r2', 'mae', 'rmse'.
    medals   True (default) prints a 1st/2nd/3rd podium above the table.
    models   'default' for kami's shortlist, or a list of model names to race.
    ignore   ['col1', 'col2'] leaves those columns out of every model.

    The winner also carries the whole race as plain rows on
    champ.bakeoff_table - every model's metrics plus train_seconds and an
    interpretability score (1-5). Useful when accuracy alone isn't what decides
    which model you ship; pair it with lana.rank() to weigh those against each
    other explicitly.

    Example:  champ = kami.bakeoff(df, target='churn', rank_by='f1')
    """
    _require_dataframe(data, "kami.bakeoff")
    if target is None:
        raise ValueError(
            "kami.bakeoff needs the column you want to predict:\n"
            "       champ = kami.bakeoff(df, target='the_column_you_want_to_predict')\n"
            "   Not sure which? Try kami.recommend(df)."
        )
    if target not in data.columns:
        raise ValueError(
            f"There is no column called '{target}'. Your columns are: {list(data.columns)}"
        )
    explain = _check_explain(explain)

    task = _detect_task(data[target], None)

    speed_note = None
    if models == "default" or models is None:
        # only the default roster gets the size-aware swap; an explicit list is
        # always raced exactly as asked
        candidates, speed_note = _pick_boosting(_BAKEOFF_MODELS[task], len(data))
    elif isinstance(models, str):
        candidates = [models]
    else:
        candidates = list(models)
    unknown = [m for m in candidates if m not in _MODELS_BY_NAME[task]]
    if unknown:
        raise ValueError(
            f"Kami doesn't know these {task} models: {unknown}\n"
            f"       Available: {sorted(_MODELS_BY_NAME[task])}\n"
            "   Run kami.models() to see them explained."
        )

    # ---- which metric decides the winner? ----
    valid_metrics = (["accuracy", "precision", "recall", "f1", "roc_auc"]
                     if task == "classification" else ["r2", "mae", "rmse"])
    imbalance = None
    if task == "classification":
        imbalance = float(data[target].dropna().value_counts(normalize=True).max())

    auto_note = None
    if rank_by == "auto":
        if task == "classification":
            # lopsided classes: accuracy flatters a model that ignores the rare class
            if imbalance is not None and imbalance >= 0.65:
                rank_by = "f1"
                auto_note = (
                    f"Your most common answer covers {imbalance:.0%} of the rows, so accuracy "
                    "would flatter a model that just predicts it every time. Ranking by F1 "
                    "instead, which only rewards actually finding the rarer answers."
                )
            else:
                rank_by = "accuracy"
        else:
            rank_by = "r2"
    rank_by = str(rank_by).lower()
    if rank_by not in valid_metrics:
        raise ValueError(
            f"rank_by='{rank_by}' isn't a {task} metric. Choose from: {valid_metrics}\n"
            "   Or leave it as 'auto' and kami will pick a sensible one."
        )

    _say(
        _wrap(
            f"Kami: Bakeoff - training {len(candidates)} models to predict '{target}', then "
            "ranking them. This trains several models, so give it a moment..."
        ),
        explain, 1,
    )
    _say("", explain, 1)

    if speed_note:
        _say(_wrap(f"Kami: {speed_note}"), explain, 1)
        _say("", explain, 1)

    if auto_note:
        _say(_wrap(f"Kami: {auto_note}"), explain, 1)
        _say("", explain, 1)

    results, failures = [], []
    for name in candidates:
        try:
            # perf_counter, not time(): it's monotonic, so a clock adjustment
            # mid-race can't produce a negative or absurd duration.
            started = time.perf_counter()
            r = train(data, target=target, model=name, explain="silent",
                      missing=missing, ignore=ignore)
            elapsed = time.perf_counter() - started
            mets = _extra_metrics(r)
            # every model is timed and scored on the SAME split, so this is apples to apples
            results.append({"name": name, "result": r, "metrics": mets,
                            "rank_value": mets.get(rank_by),
                            "train_seconds": elapsed})
        except Exception:
            failures.append(name)

    if not results:
        raise ValueError(
            "None of the models could be trained on this data. Run "
            "kami.audit(df, target='...') to look for problems first."
        )

    # models missing the ranking metric (e.g. no ROC AUC) sink to the bottom rather
    # than crashing the sort or silently winning
    lower_better = rank_by in _LOWER_IS_BETTER
    worst = float("inf") if lower_better else float("-inf")
    results.sort(key=lambda d: (d["rank_value"] if d["rank_value"] is not None else worst),
                 reverse=not lower_better)

    # ---- the podium ----
    if medals and _LEVELS.get(explain, 1) >= 1:
        podium = ["1st", "2nd", "3rd"]
        _emit("")
        for i, d in enumerate(results[:3]):
            val = _fmt_metric(rank_by, d["rank_value"])
            _emit(f"   {podium[i]}   {d['name']}")
            _emit(f"         {rank_by} {val}")
        _emit("")

    # ---- the full metric table ----
    shown = [m for m in valid_metrics
             if any(d["metrics"].get(m) is not None for d in results)]
    headers = ["Model"] + [m.upper() if m in ("r2", "mae", "rmse", "f1", "roc_auc")
                           else m.title() for m in shown]
    rows = []
    for i, d in enumerate(results, start=1):
        row = [f"{i}. {d['name']}"]
        row += [_fmt_metric(m, d["metrics"].get(m)) for m in shown]
        rows.append(row)
    direction = "lower" if lower_better else "higher"
    _show_table(headers, rows,
                f"MODEL BAKEOFF - ranked by {rank_by} ({direction} is better)",
                explain)

    # what each metric means, for anyone meeting them for the first time
    if _LEVELS.get(explain, 1) >= 2:
        _say("", explain, 2)
        for m in shown:
            _say(f"      {m:<10} {_METRIC_HELP.get(m, '')}", explain, 2)

    winner = results[0]
    winner_name, winner_result = winner["name"], winner["result"]
    winner_score = winner_result.score
    win_val = _fmt_metric(rank_by, winner["rank_value"])

    # ---- did ANY model actually find the thing we asked for? ----
    #
    # On f1/precision/recall, a score of 0 is not "a bit weak" - it means not one
    # true positive was found by the BEST model, so none of them did. Every model
    # just answered with the common category every time. Results are sorted
    # best-first, so testing the winner tests the whole field.
    #
    # This has to run BEFORE the winner announcement. Naming a "winner" here and
    # explaining "why it likely won" would dress up a total miss as a result -
    # which is precisely the self-deception this library exists to prevent. The
    # accuracy-vs-baseline caveat further down cannot catch this: on lopsided
    # data accuracy sits near the baseline and looks unremarkable while f1 is 0.
    found_nothing = (
        rank_by in _ZERO_MEANS_NOTHING_FOUND
        and winner["rank_value"] is not None
        and winner["rank_value"] <= 0
    )

    _say("", explain, 1)

    if found_nothing:
        rare = None
        if task == "classification":
            counts = data[target].dropna().value_counts(normalize=True)
            if len(counts) > 1:
                rare = counts.index[-1]
        rare_txt = f" (the rare answer here is '{rare}')" if rare is not None else ""
        _say(_wrap(
            f"Kami: NO MODEL FOUND ANYTHING. Every model scored {rank_by} = "
            f"{win_val}, and on this metric zero has a specific meaning: not one "
            f"model correctly identified a single case of what you're predicting"
            f"{rare_txt}. They all just answered with the common category every "
            f"time. There is no winner here - this is not a close race."), explain, 1)
        _say("", explain, 1)
        _say(_wrap(
            "Accuracy would look fine, which is exactly the trap: getting every "
            "rare case wrong barely dents it when the rare case is uncommon.",
            first="      ", indent="      "), explain, 1)
        _say("", explain, 1)
        _say("   Worth trying, roughly in this order:", explain, 1)
        _say("      - Are the columns that would explain it actually in the data?", explain, 1)
        _say("        This is the likeliest answer, and no model can fix it.", explain, 1)
        _say("      - Collect more examples of the rare case if you can.", explain, 1)
        _say("      - Tell the model the rare case matters:", explain, 1)
        _say("            from sklearn.linear_model import LogisticRegression", explain, 1)
        _say("            m = LogisticRegression(class_weight='balanced')", explain, 1)
        _say(_wrap(
            "The returned model is still here if you want to inspect it - but "
            "don't ship it, and don't read the ranking above as meaningful.",
            first="      ", indent="      "), explain, 1)
    else:
        _say(_wrap(f"Kami: Winner - {winner_name} ({rank_by} = {win_val})."), explain, 1)
        _say(_wrap(f"Why it likely won: {_bakeoff_why(winner_name)}",
                   first="      ", indent="      "), explain, 1)

        # ---- runner-up advice: the best model isn't always the one to ship ----
        # Skipped entirely when nothing was found: "came within a hair" is absurd
        # when both models are sitting at zero.
        if len(results) > 1:
            runner = results[1]
            w_val, r_val = winner["rank_value"], runner["rank_value"]
            if w_val is not None and r_val is not None:
                gap = abs(w_val - r_val)
                close = gap <= (0.02 if rank_by not in _LOWER_IS_BETTER else abs(w_val) * 0.02)
                tradeoff = _bakeoff_tradeoff(runner["name"])
                if close and tradeoff:
                    _say("", explain, 1)
                    _say(_wrap(
                        f"Worth a look: {runner['name']} came within a hair "
                        f"({_fmt_metric(rank_by, r_val)}) and is {tradeoff}. When two models are "
                        f"this close, the simpler or faster one is often the better choice.",
                        first="      ", indent="      "), explain, 1)

    # honest caveat when even the winner has no real signal.
    # NOTE: this compares like with like - baseline is an accuracy, so the number
    # quoted here is the winner's accuracy, not whatever rank_by happens to be.
    # Suppressed when found_nothing already fired: we've said something stronger,
    # and following it with "barely beats guessing" would only soften it.
    if found_nothing:
        pass
    elif task == "classification":
        baseline = float(data[target].dropna().value_counts(normalize=True).max())
        if winner_score <= baseline + 0.01:
            _say(_wrap(
                f"Kami: HEADS UP - even the best model ({winner_score:.1%} accuracy) barely beats "
                f"just guessing the most common answer ({baseline:.0%}). None of these found a "
                f"strong pattern; the useful signal may not be in your columns."), explain, 1)
    elif winner_score <= 0:
        _say(_wrap(
            f"Kami: HEADS UP - even the best model scored R2 {winner_score:.3f}, no better than "
            f"guessing the average. None of these found real signal in your columns."), explain, 1)

    if failures:
        _say(_wrap(f"(Couldn't train: {failures} - skipped those.)", first="   ", indent="   "),
             explain, 1)

    _say("", explain, 1)
    _say("   To use the winner, save it first (put 'champ =' in front), then:", explain, 1)
    _say(f"       champ = kami.bakeoff(df, target='{target}')", explain, 1)
    _say("       champ.predict(new_row)          # predict on new data", explain, 1)
    _say("       kami.plot_predictions(champ)    # or see how good it is", explain, 1)
    if task == "classification":
        _say("   Care more about catching the rare answer than overall accuracy?", explain, 1)
        _say(f"       champ = kami.bakeoff(df, target='{target}', rank_by='recall')", explain, 1)
    _say(_wrap(
        "If you ran kami.bakeoff(...) without 'champ =' in front, the winner was shown but "
        "not saved - run it again with 'champ =' so you can use it. (Scores come from one "
        "split, so very close results aren't a firm tie-breaker.)",
        first="   ", indent="   "), explain, 1)

    # ---- the race as plain data, for anyone who wants to decide differently ----
    #
    # rank_by collapses a many-sided decision into one number. That's the right
    # default, but shipping a model is a trade-off: accuracy against training
    # cost against whether you can explain it to anyone. This table hands the
    # whole race back as plain flat dicts so you can weigh those against each
    # other yourself - including with lana, which exists to do exactly that:
    #
    #     champ = kami.bakeoff(df, target="churn")
    #     lana.show(lana.rank(champ.bakeoff_table,
    #                         priority={"f1": 5, "train_seconds": 2,
    #                                   "interpretability": 3},
    #                         lower_better=["train_seconds"]))
    #
    # Deliberately plain data: no trained models are kept in here, so the table
    # stays small, printable, and JSON-serialisable. Ordered best-first by
    # whatever rank_by was, so row 0 is always the winner kami announced.
    table = []
    for d in results:
        row = {"model": d["name"]}
        row.update({m: d["metrics"].get(m) for m in shown})
        row["train_seconds"] = round(d["train_seconds"], 4)
        row["interpretability"] = _bakeoff_interpretability(d["name"])
        table.append(row)
    winner_result.bakeoff_table = table

    if _LEVELS.get(explain, 1) >= 2:
        _say("", explain, 2)
        _say(_wrap(
            "The whole race is on champ.bakeoff_table as plain rows (metrics, "
            "train_seconds, interpretability) - useful when accuracy alone "
            "isn't what decides which model you ship.",
            first="   ", indent="   "), explain, 2)

    return winner_result