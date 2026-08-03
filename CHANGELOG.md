# Changelog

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
