# Changelog

## 0.9.2 — kami: you make the decisions now

Driven entirely by one user's report of getting stuck. Four complaints, four
changes.

### Fixed — text columns were silently skipped on pandas 3.0

**This one had shipped.** pandas spells a text column three ways: `object`,
the `string` extension dtype, and — as of 3.0, straight out of `read_csv` —
`str`. The checks in `clean()` tested for the first one only.

The failure mode is the bad kind. Nothing raised. Every text column was
skipped, and the summary reported *"No stray spaces found"* on a column full
of them. Placeholder text like `'NA'` was never converted while the step
announced success. Anyone on a current pandas was being told their data was
clean when it had not been touched.

There is now one `_is_text_series()` helper, written as an exclusion (not
numeric, not boolean, not a date, not categorical → text) so a fourth spelling
can't reintroduce it, plus tests that run the real cleaning steps across every
dtype and assert the values actually changed. A separate test asserts the
*report* finds the same problems the *fixers* fix — those two disagreeing is
how this hid.

### `clean()` no longer cleans. It tells you what to run.

Cleaning was one function doing eight things, printing a summary after
everything was already done. You could not see what changed, run one piece, or
learn the name of anything.

`kami.clean(df)` now inspects and **reports**, listing only the steps your
data actually needs and naming the exact command for each. It changes nothing
and says so. Eight new functions do the work, one decision each:

```
df = kami.fix_column_names(df)        'Total Sales ' -> 'total_sales'
df = kami.fix_missing_tokens(df)      'NA', '?', 'unknown' -> real blanks
df = kami.fix_spaces(df)              'Texas ' -> 'Texas'
df = kami.fix_case(df, style='lower') 'TEXAS', 'Texas' -> 'texas'
df = kami.fix_types(df)               '$1,234' -> 1234.0, text -> dates
df = kami.drop_empty(df)              entirely blank rows and columns
df = kami.drop_duplicates(df)         repeated rows
kami.check_outliers(df)               extreme values - reports, never deletes
```

Each says what it does, why the step exists at all, and shows before → after.
`fix_spaces` and `fix_case` report distinct-value counts falling, because that
collapse is the whole point and is otherwise invisible.

The order is deliberate and stated: duplicates come **last**, because two rows
reading `'Texas '` and `'texas'` are not duplicates until the spaces and the
case are fixed. Dropping duplicates first misses them.

`check_outliers()` reports and refuses to act. An outlier is not automatically
an error, and deleting extremes to make a model look better is one of the
easiest ways to fool yourself. It lists the three things an outlier can be and
says that *keep it* is usually the right answer.

`df = kami.clean(df, apply=True)` still does everything at once.

### `suggest_model()` — the choice point that was missing

`train()` recommended RandomForest and then trained it, in the same breath. The
user never reached a moment where a decision was theirs, and reported not
realising a choice existed.

`kami.suggest_model(df, target='price')` ranks three models that suit your
data, gives the reason each fits, says what each one **costs** you, rates how
readable it is out of 5 — and trains nothing. You pick.

`train()` keeps its default, because failing without a model would be friction
on every run. But it now leads with `>> You did not pick a model, so kami
chose RandomForest for you` instead of five paragraphs justifying the choice.
A test asserts every model `suggest_model()` offers is one `train()` accepts.

### Charts say what their axes mean

`quickplot()` drew a grid of histograms and bar charts with **no axis labels at
all**. It now prints a *"how to read these"* block before the window opens and
labels every axis — `number of rows in that bin`, not `count`. The heatmap now
states on the axes that both list the same columns, which is the part that
confuses people first.

### `engineer()` builds only what you choose

`kami.engineer(df, target='price', build=[1, 3])` creates just those ideas.
Building one at a time is the better habit anyway: train, check whether the
score moved, keep it only if it did.

### Less talking by default

`explain='deep'` and `explain='brief'` are real names now (the levels existed
as `teacher` and `guide`; nobody guessed them). Conceptual passages moved to
`deep`. The default is findings and the next command.

### Also fixed

- Nine places still printed `df = kami.clean(df)`, which under the new
  behaviour hands back your **uncleaned** frame. All updated. A new test
  scrapes every `kami.<name>(` out of `roadmap()`'s output and asserts the
  function exists.
- `ablevlabs.__version__` said `0.6.2` while the package was 0.9.1.

343 tests.

## 0.9.1 — kami: the workflow has a spine

Every stage of real analysis now has a **name**, and each one ends by pointing
at the next:

| Question | Function |
|---|---|
| What have I got? | `load()` |
| What's in it? | `look()` |
| What patterns are in it? | **`eda()`** *(new)* |
| Can I trust it? | `audit()` |
| Fix what the audit found | `clean()` |
| Can I build better columns? | **`engineer()`** *(new)* |
| Can I predict it? | `train()` |
| How good is it? | **`evaluate()`** *(new)* |
| Why did it predict that? | **`explain()`** *(new)* |
| Use it | `predict()` |

The capability for three of these already existed — scattered across
`quickplot`, `heatmap`, `plot_predictions`, `feature_importance` and
`whatif`. **A function nobody can find is a function that does not exist**,
which is exactly how a user concluded kami had no way to clean data when
`clean()` had been there the whole time.

`kami.roadmap()` shows the full path, and there is a test that walks every
step of it end to end. If any stage stops working against the one before it,
the suite fails.

**`eda()`** — insights before charts. Which columns move with your answer,
which are lopsided, which barely vary, which are saying the same thing twice.
Six histograms tell a beginner nothing; *"school_rating barely moves, and
sqft explains most of price"* does.

**`engineer()`** — suggests features and explains why, and only builds them if
you pass `apply=True`. It splits dates apart and computes per-unit rates, and
is honest that the valuable ideas here come from knowing your subject rather
than from a library. It leads with the warning that matters: a feature built
from something you only know *after* the answer is leakage.

It also refuses one specific feature by name. `price_per_sqft` is the first
thing anyone reaches for on a housing dataset, and when `price` is the target
it is poison — a column built from the answer hands the answer to the model.
You get a near-perfect score and a model that fails completely in use, because
at prediction time there is no `price` to divide with. `engineer()` lists it as
**DO NOT BUILD THIS**, says why, and cannot construct it even with
`apply=True`. Refusing quietly would have taught nothing; the trap is the
lesson.

**`evaluate()`** — the score next to what it means. Your typical error in real
units, what you'd get by not modelling at all, and a blunt warning when
accuracy only matches the majority-class baseline.

**`explain()`** — which columns the model leaned on, how far to trust that
ranking, and the distinction people get wrong most often: importance says the
model *used* a column, not that changing it would change the answer.

### Fixed

- **`roadmap()` and `look()` taught different workflows.** `roadmap()` listed
  `CLEAN (optional)` at step 2 — *before* exploring or auditing. You cannot
  sensibly fix problems you have not looked for, and a step labelled optional
  is a step nobody takes. Both now teach the same order, with a test asserting
  they agree.

### Column types get their real names

`look()` now shows the data-science term beside the plain-English one:

```
sqft        whole numbers (integer), e.g. 3419, 2528, 4360   (467 distinct)
bathrooms   decimal numbers (float),  e.g. 3.8, 2.1, 4.5      (41 distinct)
```

Plain English first, because that is what makes the column make sense. The
real term in brackets, because that is what every tutorial, error message and
colleague will call it — and there is no reason to make someone learn it
twice.

One deliberate disagreement: a float column whose values all happen to be
whole reads as **"whole numbers"** and still reports **`(float)`**. Those two
labels contradicting each other is the point — it is exactly the gap that
confuses people when `3.0 == 3` is `True` but the types differ, or when a
supposedly-integer column prints with a `.0`. `look()` adds a note when it
spots the case rather than smoothing it over.

Text reports as `string` or `object (text)` depending on your pandas version,
since newer releases have a real string dtype. Whichever it says is what
`df.dtypes` will actually show you.

### `look()` routes you through the actual workflow

The numbered steps used to read *decide a target → look again → train*, with
auditing mentioned in a "tip" **underneath** — after training had already been
recommended — and cleaning not mentioned at all.

So everyone went straight from `look()` to `train()`, which is precisely the
habit this library exists to break. The steps now say:

```
1.  Decide which column you want to predict.
2.  Check whether you can TRUST the data:   kami.audit(df, target='price')
3.  Fix what it found:                      df = kami.clean(df)
4.  Look again WITH the target.
5.  Then train it.
```

You can still skip to step 5 and it will work. It just says what that costs:
*"a model built on data you never checked is a number you cannot defend."*

### The multicollinearity warning described the wrong mechanism

It said the ranking's ORDER was unstable and might flip with a different seed.
Measured on real data, that badly undersold it — dropping one of two entangled
columns cost only **0.16 R²**, and the column that had shown **0%** importance
jumped to **85%**.

That isn't reordering, it's suppression. A tree picks one column at every
split, so when two carry the same information the marginally better one wins
every time and the other is left at zero. **A column showing 0% is not
necessarily useless — it may just be standing behind its twin.**

The warning now says that, distinguishes tree behaviour (winner-takes-all)
from linear behaviour (weight split arbitrarily), and hands you the one
experiment that settles it:

```python
kami.train(df.drop(columns=['sqft']), target='price')
```

If the score barely moves, the others were carrying the same signal all along.

### Fixed

- **`look()` suggested a call that raised `TypeError`.** It printed
  `kami.clean(df, target='price')`, but `clean()` takes no `target` argument.
  Anyone who copied that line got an error. There is now a test asserting
  `look()` never prints it, and another that runs the entire suggested
  workflow end to end — the cheapest guard against recommending an API that
  has drifted.
- Long column names are now truncated rather than only padded. A 40-character
  name used to knock every other row of the profile out of alignment.
- The line-width budget in `look()` is now actually enforced. It granted a
  minimum of ten characters to the examples even when only one was free, so a
  row with a long name and short values (`1, 2, 3`) overran without ever
  triggering truncation.

## 0.9.0 — kami: statistical corrections

**This release changes numbers you may already have written down.** Every
change below fixes something that was reporting a result which was technically
computed but statistically misleading. If a score or a ranking moves after you
upgrade, the new one is the honest one.

### Breaking

**`feature_importance()` now refuses to rank plain `LinearRegression`.**
It raises instead of printing. A coefficient's size depends on its column's
units, so on unscaled data one may be "per dollar" and the next "per year" —
ranking those measures your choice of measurement unit, not importance. The
error names the two ways forward: `model='Ridge'` (kami standardizes it for
you) or a tree model.

The previous behaviour printed the ranking with a caveat underneath. A caveat
does not unmake a claim, and the ranking is the claim.

**`Ridge` and `Lasso` are now standardized, and tune their own penalty.**
Both are `RidgeCV`/`LassoCV` under the hood — you still ask for `'Ridge'` and
kami still reports "Ridge". Two consequences:

- *Scaling.* A penalty applied to unscaled coefficients punishes a column for
  being measured in small numbers rather than for being unhelpful. Ridge and
  Lasso were producing genuinely different models, not just differently
  labelled ones.
- *Alpha.* sklearn's default `alpha=1.0` is a placeholder, not a
  recommendation. On a benchmark where the answer was literally a straight
  line, a default-alpha Lasso scored **0.799** while LinearRegression scored
  **0.998** — the penalty was eating the real signal. Alpha is now chosen by
  cross-validation.

**`SVR` and `MLPRegressor` now scale the target.** Their defaults assume the
answer is a small number: SVR's `epsilon=0.1` is meaningless against a house
price near 600,000, and MLP's output layer cannot reach that range. On a
benchmark where every other model scored 0.98, these two scored **−0.008** and
**−29.0**. That was never their performance — it was a units problem being
reported as a bad model. Predictions come back in your original units.

### Added

- **Multicollinearity detection.** `train()` reports when columns move
  together, and `feature_importance()` says the ranking is *unstable* rather
  than wrong. When two columns carry the same information the model splits the
  credit arbitrarily, so their order can flip with a different `random_state`.
  This is the commonest reason an importance ranking "looks wrong".
  Permutation importance does not fix it either — the warning says so.
- **Duplicate row detection.** `train()` warns when rows are exact copies,
  which inflates every cross-validated score (a copy of a training row lands
  in the test fold), and separately when rows have identical features but
  different answers, which caps any achievable score.
- **A baseline for regression.** Classification was always told what guessing
  looks like; regression got an R² with nothing to judge it against. The
  scorecard now shows the RMSE of always predicting the average, and says the
  comparison in plain English — including "no better than guessing" when true.
- **`result.correlated_pairs`** — entangled column pairs with their
  correlation, for use in your own code.
- **Tree importance now warns about its own bias.** Gini importance favours
  columns with many distinct values, so an ID or timestamp can outrank a real
  driver.

### Fixed

- `MLPRegressor`/`MLPClassifier` `max_iter` 1000 → 3000. The old value threw
  `ConvergenceWarning` on three benchmark datasets, and an unconverged model
  reports a score for a fit it never finished.

### Verified

- 244 tests, including a reproducibility test per model — every one of the 19
  models must return an identical score twice from the same seed, plus a test
  that a *different* seed actually moves a stochastic model (a seed that
  changes nothing looks like control you do not have).
- A benchmark suite of 11 datasets whose answers are known by construction:
  a straight line, pure noise, a step function, one real driver among decoys,
  entangled columns, duplicate rows, heavy missingness, a separable
  classification, a coin flip, XOR, and a 95/5 imbalance. All 22 checks pass.

  The `pure_noise` case is the important one: with no relationship in the data
  at all, every model must score at or below zero. Anything claiming otherwise
  has found a leak rather than a pattern.

### Measured and deliberately not changed

Median imputation happens before cross-validation, which is a real
methodological error. It was measured across three dataset sizes and four
missingness levels, averaged over five seeds: the largest gap was **0.015 R²**
and most were under 0.003 — noise. The fix is a breaking change to
`result.fill_values` and `feature_columns` for no measurable benefit, so it
waits until the internals are reworked for another reason.

Worth stating because the mechanism sounds alarming and the magnitude is not.
It would matter with target encoding or pre-split scaling; kami does neither.
