"""
Tests for the kami module (ablevlabs.kami).

A test file is just code that checks your library still does what it should.
Each test runs Kami on a small sample dataset and then `assert`s that the result
is sensible. If you ever change Kami and accidentally break something, these
tests turn red and tell you immediately.

Run them from the project root:
    pytest                       # runs every test in the project
    pytest tests/test_kami.py -v # runs just these, with names shown
"""

import matplotlib

matplotlib.use("Agg")  # render charts to memory/files, no screen needed

import re

import numpy as np
import pandas as pd
import pytest

from ablevlabs import kami

# --- small reusable sample datasets -----------------------------------------


def _classification_df():
    """A tiny dataset with an ID column, a text column, and a yes/no target."""
    rng = np.random.default_rng(0)
    n = 200
    score = rng.normal(0, 1, n)
    return pd.DataFrame(
        {
            "user_id": range(n),  # ID -> should be dropped
            "feature_a": score,
            "plan": rng.choice(["Basic", "Pro"], n),  # text -> should be encoded
            "signed_up": np.where(score > 0, "Yes", "No"),  # yes/no -> classification
        }
    )


def _regression_df():
    """A tiny dataset whose target is a continuous number."""
    rng = np.random.default_rng(1)
    n = 200
    x = rng.normal(0, 1, n)
    return pd.DataFrame(
        {
            "x": x,
            "y": x * 3 + rng.normal(0, 0.1, n),  # numeric target -> regression
        }
    )


def _missing_df():
    """A regression dataset with missing values in one feature column."""
    rng = np.random.default_rng(2)
    n = 200
    x = rng.normal(0, 1, n)
    extra = rng.normal(0, 1, n)
    extra[:40] = np.nan  # 40 missing values in 'extra'
    return pd.DataFrame(
        {
            "x": x,
            "extra": extra,
            "y": x * 3 + rng.normal(0, 0.1, n),
        }
    )


# --- the tests --------------------------------------------------------------


def test_train_returns_result_with_expected_fields():
    result = kami.train(_classification_df(), target="signed_up", explain="silent")
    assert result.target == "signed_up"
    assert result.model_name == "RandomForestClassifier"
    assert 0.0 <= result.score <= 1.0  # accuracy is a proportion


def test_detects_classification():
    result = kami.train(_classification_df(), target="signed_up", explain="silent")
    assert result.task == "classification"


def test_detects_regression():
    result = kami.train(_regression_df(), target="y", explain="silent")
    assert result.task == "regression"
    assert result.rmse is not None  # regression reports an RMSE


def test_id_column_is_dropped():
    result = kami.train(_classification_df(), target="signed_up", explain="silent")
    assert not any("user_id" in str(col) for col in result.feature_columns)


def test_predict_returns_one_prediction_per_row():
    result = kami.train(_classification_df(), target="signed_up", explain="silent")
    new_rows = pd.DataFrame(
        {
            "user_id": [999, 1000],
            "feature_a": [2.5, -2.5],
            "plan": ["Pro", "Basic"],
        }
    )
    preds = result.predict(new_rows)
    assert len(preds) == 2


def test_raw_is_the_underlying_sklearn_model():
    from sklearn.ensemble import RandomForestClassifier

    result = kami.train(_classification_df(), target="signed_up", explain="silent")
    assert isinstance(result.raw, RandomForestClassifier)


def test_accepts_a_custom_model():
    from sklearn.linear_model import LogisticRegression

    result = kami.train(
        _classification_df(),
        target="signed_up",
        model=LogisticRegression(max_iter=1000),
        explain="silent",
    )
    assert result.model_name == "LogisticRegression"


def test_accepts_a_model_by_name():
    result = kami.train(
        _regression_df(), target="y", model="LinearRegression", explain="silent"
    )
    assert result.model_name == "LinearRegression"


def test_bad_target_raises_a_clear_error():
    with pytest.raises(ValueError):
        kami.train(_classification_df(), target="does_not_exist", explain="silent")


def test_bad_explain_raises_a_clear_error():
    with pytest.raises(ValueError):
        kami.train(_classification_df(), target="signed_up", explain="loud")


# --- the new missing-values behaviour ---------------------------------------


def test_missing_fills_by_default():
    # default missing="fill" -> Kami fills blanks and trains, no blocking
    result = kami.train(_missing_df(), target="y", explain="silent")
    assert result.score is not None


def test_missing_ask_stops_and_prompts():
    # missing="ask" is the opt-in that forces the user to choose
    with pytest.raises(ValueError, match="decide how to handle"):
        kami.train(_missing_df(), target="y", missing="ask", explain="silent")


def test_missing_fill_trains_successfully():
    result = kami.train(_missing_df(), target="y", missing="fill", explain="silent")
    assert result.task == "regression"


def test_missing_drop_trains_successfully():
    result = kami.train(_missing_df(), target="y", missing="drop", explain="silent")
    assert result.task == "regression"


def test_bad_missing_raises_a_clear_error():
    with pytest.raises(ValueError):
        kami.train(_missing_df(), target="y", missing="banana", explain="silent")


# --- Wave 1: the expanded model menu ----------------------------------------


def test_new_regression_models_by_name():
    """Every regression model in the menu should train when chosen by name."""
    for name in [
        "Ridge",
        "Lasso",
        "KNeighborsRegressor",
        "SVR",
        "DecisionTreeRegressor",
        "GradientBoostingRegressor",
        "MLPRegressor",
    ]:
        result = kami.train(_regression_df(), target="y", model=name, explain="silent")
        assert result.model_name == name


def test_new_classification_models_by_name():
    """Every classification model in the menu should train when chosen by name."""
    for name in [
        "GaussianNB",
        "KNeighborsClassifier",
        "SVC",
        "DecisionTreeClassifier",
        "GradientBoostingClassifier",
        "MLPClassifier",
    ]:
        result = kami.train(
            _classification_df(), target="signed_up", model=name, explain="silent"
        )
        assert result.model_name == name


def test_unknown_model_name_lists_valid_options():
    """A wrong model name should fail with the list of names the user can pick."""
    with pytest.raises(ValueError, match="Ridge"):
        kami.train(
            _regression_df(), target="y", model="NotARealModel", explain="silent"
        )


def test_info_runs_without_error():
    """kami.info() should print the getting-started guide without crashing."""
    kami.info()


# --- kami.load(): multi-format loading + honest errors ----------------------


def test_load_roundtrips_csv_and_json(tmp_path):
    """load() should read back what we write, for the always-available formats."""
    df = _regression_df()
    csv_path = tmp_path / "data.csv"
    json_path = tmp_path / "data.json"
    df.to_csv(csv_path, index=False)
    df.to_json(json_path, orient="records")
    assert kami.load(str(csv_path)).shape == df.shape
    assert kami.load(str(json_path)).shape == df.shape


def test_load_explains_sql_files():
    """A .sql file isn't a table; load() should say so clearly instead of crashing."""
    with pytest.raises(ValueError, match="database"):
        kami.load("dump.sql")


def test_load_rejects_unknown_extension():
    """An unsupported extension should list the formats that ARE supported."""
    with pytest.raises(ValueError, match="recognise"):
        kami.load("mystery.xyz")


def test_load_missing_file_is_friendly():
    """A missing file should raise FileNotFoundError with a readable message."""
    with pytest.raises(FileNotFoundError, match="couldn't find"):
        kami.load("definitely_not_here.csv")


def test_fully_empty_column_is_dropped(tmp_path):
    """A 100%-empty feature column can't be filled, so train() should drop it and run."""
    df = _regression_df()
    df["all_blank"] = np.nan
    result = kami.train(df, target="y", missing="fill", explain="silent")
    assert "all_blank" not in result.feature_columns


# --- look()'s per-column breakdown ------------------------------------------


def test_plain_dtype_descriptions():
    """Column types should map to plain-English words."""
    assert kami._plain_dtype(pd.Series([1, 2, 3])) == "whole numbers"
    assert kami._plain_dtype(pd.Series([1.5, 2.7])) == "decimal numbers"
    assert (
        kami._plain_dtype(pd.Series([2.0, 3.0])) == "whole numbers"
    )  # whole-valued floats
    assert kami._plain_dtype(pd.Series(["a", "b"])) == "text"
    assert kami._plain_dtype(pd.Series([True, False])) == "true/false"
    assert kami._plain_dtype(pd.to_datetime(["2024-01-01", "2024-02-01"])) == "dates"


def test_look_shows_a_line_per_column(capsys):
    """look() should print a profile line for every column."""
    df = _classification_df()
    kami.look(df)
    printed = capsys.readouterr().out
    for col in df.columns:
        assert col in printed
    assert "What each column holds" in printed


# --- kami.predict() convenience wrapper -------------------------------------


def test_kami_predict_matches_result_predict():
    """kami.predict(result, X) should equal result.predict(X)."""
    df = _regression_df()
    result = kami.train(df, target="y", explain="silent")
    new_rows = df.drop(columns=["y"]).head(5)
    import numpy as np

    assert np.allclose(kami.predict(result, new_rows), result.predict(new_rows))


def test_kami_predict_rejects_non_result():
    """Passing something that isn't a kami.train() result gives a clear error."""
    with pytest.raises(ValueError, match="kami.train"):
        kami.predict("not a result", _regression_df())


# --- predict() accepts friendly input shapes --------------------------------


def test_predict_accepts_a_dict():
    """A single new row can be passed as a plain dict."""
    df = _regression_df()
    result = kami.train(df, target="y", explain="silent")
    row = {c: df[c].iloc[0] for c in result.input_columns}
    preds = kami.predict(result, row)
    assert len(preds) == 1


def test_predict_accepts_list_of_dicts():
    """Several new rows can be passed as a list of dicts."""
    df = _regression_df()
    result = kami.train(df, target="y", explain="silent")
    rows = [{c: df[c].iloc[i] for c in result.input_columns} for i in range(3)]
    preds = kami.predict(result, rows)
    assert len(preds) == 3


def test_predict_loose_values_give_friendly_error():
    """Passing loose values (not a dict/DataFrame) explains the right format."""
    df = _regression_df()
    result = kami.train(df, target="y", explain="silent")
    with pytest.raises(ValueError, match="named columns"):
        result.predict([1, 2, 3])


def test_fill_values_recorded_when_filling():
    """result.fill_values reports exactly what Kami put into the blanks."""
    result = kami.train(_missing_df(), target="y", explain="silent")
    assert "extra" in result.fill_values
    # the missing column is numeric, so it should be filled with a number (the median)
    assert isinstance(result.fill_values["extra"], float)


def test_fill_values_empty_when_nothing_missing():
    """Clean data invents nothing, so fill_values is empty."""
    result = kami.train(_regression_df(), target="y", explain="silent")
    assert result.fill_values == {}


def test_fill_values_empty_when_dropping():
    """missing='drop' removes rows rather than inventing values, so nothing is recorded."""
    result = kami.train(_missing_df(), target="y", missing="drop", explain="silent")
    assert result.fill_values == {}


def test_example_row_is_an_editable_template():
    """example_row() returns a complete, editable row that predict accepts."""
    df = _regression_df()
    result = kami.train(df, target="y", explain="silent")
    template = result.example_row()
    # it covers exactly the input columns (no target)
    assert set(template) == set(result.input_columns)
    assert "y" not in template
    # editing it and predicting works...
    template[result.input_columns[0]] = 123.0
    preds = kami.predict(result, template)
    assert len(preds) == 1
    # ...and editing the copy does not corrupt the stored template
    assert result.example_row()[result.input_columns[0]] != 123.0


def test_result_exposes_input_columns():
    """The result should know the original input columns the user types for predict."""
    df = _regression_df()
    result = kami.train(df, target="y", explain="silent")
    assert "y" not in result.input_columns
    assert len(result.input_columns) >= 1


# --- diversity: Kami must work on MANY kinds of data, not just one ----------
# These run the whole flow (look -> train -> predict) against deliberately
# different datasets, so dataset-specific assumptions get caught automatically
# instead of by hand-testing a new file each time.


def _div_regression_signal():
    rng = np.random.default_rng(11)
    n = 250
    a = rng.normal(0, 1, n)
    b = rng.uniform(0, 100, n)
    return pd.DataFrame(
        {"a": a, "b": b, "price": 5 * a + 0.3 * b + rng.normal(0, 1, n)}
    )


def _div_mixed_classification():
    rng = np.random.default_rng(12)
    n = 250
    age = rng.integers(18, 80, n)
    region = rng.choice(["North", "South", "East", "West"], n)  # text
    premium = rng.random(n) > 0.5  # bool
    churn = np.where((age > 60) | (region == "North"), "yes", "no")
    return pd.DataFrame(
        {"age": age, "region": region, "premium": premium, "churn": churn}
    )


def _div_all_text():
    rng = np.random.default_rng(13)
    n = 250
    color = rng.choice(["red", "green", "blue"], n)
    shape = rng.choice(["circle", "square"], n)
    return pd.DataFrame(
        {"color": color, "shape": shape, "label": np.where(color == "red", "A", "B")}
    )


def _div_with_dates():
    rng = np.random.default_rng(14)
    n = 250
    dates = pd.to_datetime(
        ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01", "2024-05-01"]
    )
    return pd.DataFrame(
        {
            "when": rng.choice(dates, n),  # datetime column
            "amount": rng.uniform(0, 500, n),
            "is_high": (rng.uniform(0, 500, n) > 250).astype(int),
        }
    )


def _div_no_signal():
    rng = np.random.default_rng(15)
    n = 250
    return pd.DataFrame(
        {
            "x1": rng.normal(0, 1, n),
            "x2": rng.uniform(0, 1, n),
            "y": rng.normal(0, 1, n),
        }
    )  # target unrelated to x1/x2


@pytest.mark.parametrize(
    "builder,target,task",
    [
        (_div_regression_signal, "price", "regression"),
        (_div_mixed_classification, "churn", "classification"),
        (_div_all_text, "label", "classification"),
        (_div_with_dates, "is_high", "classification"),
        (_div_no_signal, "y", "regression"),
    ],
)
def test_runs_end_to_end_on_diverse_data(builder, target, task):
    """look -> train -> predict must all work on any of these shapes."""
    df = builder()
    kami.look(df, target=target)  # must not raise
    result = kami.train(df, target=target, missing="fill", explain="silent")
    assert result.task == task
    assert isinstance(result.score, float)
    row = {c: df[c].iloc[0] for c in result.input_columns}
    assert len(kami.predict(result, row)) == 1


def test_messages_never_assume_a_specific_dataset(capsys):
    """If a test-context word ever leaks into Kami's output, this fails."""
    df = _div_no_signal()
    kami.look(df, target="y")
    kami.train(df, target="y", missing="fill", explain="teacher")
    out = capsys.readouterr().out.lower()
    for banned in ("lottery", "powerball", "powerplay", "dragon ball", "spacex"):
        assert banned not in out, f"'{banned}' leaked into Kami's output"


def test_small_diverse_dataset_warns_and_runs(capsys):
    df = _div_regression_signal().head(20)
    result = kami.train(df, target="price", missing="fill", explain="guide")
    assert result.score is not None
    assert "small" in capsys.readouterr().out.lower()  # small-data warning fired


def test_missing_handled_across_policies():
    df = _div_regression_signal()
    df.loc[df.sample(30, random_state=0).index, "a"] = np.nan
    assert (
        kami.train(df, target="price", missing="fill", explain="silent").score
        is not None
    )
    assert (
        kami.train(df, target="price", missing="drop", explain="silent").score
        is not None
    )


def test_predict_on_a_row_with_a_blank_is_quiet(recwarn):
    """Predicting on a real row that has a blank cell must not emit noisy warnings."""
    df = _div_regression_signal()
    result = kami.train(df, target="price", explain="silent")
    row = {c: df[c].iloc[0] for c in result.input_columns}
    row[result.input_columns[0]] = float(
        "nan"
    )  # a blank, like evolves_from on a base form
    preds = kami.predict(result, row)
    assert len(preds) == 1
    assert not any("empty slice" in str(w.message).lower() for w in recwarn.list)


def test_train_with_no_arguments_gives_a_friendly_error():
    """kami.train() with nothing should explain what to do, not raise a raw TypeError."""
    with pytest.raises(ValueError, match="kami.look"):
        kami.train()


def test_train_with_only_data_gives_a_friendly_error():
    """Forgetting the target should be explained, not crash cryptically."""
    df = _regression_df()
    with pytest.raises(ValueError, match="predict"):
        kami.train(df)


def test_train_with_non_dataframe_gives_a_friendly_error():
    """Passing something that isn't a table should be caught with a clear message."""
    with pytest.raises(ValueError, match="DataFrame"):
        kami.train("not a dataframe", target="y")


def test_load_points_to_look(capsys, tmp_path):
    """After loading, Kami should tell the user the next step is kami.look(df)."""
    path = tmp_path / "mini.csv"
    _regression_df().to_csv(path, index=False)
    kami.load(str(path))
    out = capsys.readouterr().out
    assert "kami.look(df)" in out


def test_look_without_target_guides_to_target_and_train(capsys):
    """look(df) with no target must point the user to look-with-target AND to train."""
    kami.look(_regression_df())
    out = capsys.readouterr().out
    assert "kami.look(df, target=" in out
    assert "result = kami.train(df, target=" in out


def test_no_output_line_runs_off_the_screen(capsys):
    """No single line of Kami's narration should be absurdly long (the HEADS-UP bug)."""
    df = _div_no_signal()  # triggers the long HEADS-UP message
    kami.train(df, target="y", explain="teacher")
    lines = capsys.readouterr().out.split("\n")
    longest = max(lines, key=len)
    assert len(longest) <= 100, f"line too long ({len(longest)}): {longest!r}"


def test_training_results_shown_as_a_highlighted_block(capsys):
    """The score should appear in its own labelled block, not buried in prose."""
    df = _div_regression_signal()
    kami.train(df, target="price", explain="guide")
    out = capsys.readouterr().out
    assert "TRAINING RESULTS" in out
    assert "R2 score" in out


def test_training_ends_with_next_steps(capsys):
    """After predicting, the user should be given a direction to go next."""
    df = _div_regression_signal()
    kami.train(df, target="price", explain="guide")
    out = capsys.readouterr().out
    assert "What you can try next" in out
    assert "kami.models(" in out


# --- example_row template printing ------------------------------------------


def test_example_row_prints_the_template(capsys):
    """Calling example_row() should SHOW the row (so the user can see what to edit)."""
    df = _regression_df()
    result = kami.train(df, target="y", explain="silent")
    capsys.readouterr()  # clear training output
    result.example_row()
    out = capsys.readouterr().out
    assert "editable row template" in out
    assert "new_row[" in out  # shows the edit syntax for each column


def test_example_row_can_stay_silent(capsys):
    """example_row(show=False) returns the dict without printing."""
    df = _regression_df()
    result = kami.train(df, target="y", explain="silent")
    capsys.readouterr()
    row = result.example_row(show=False)
    assert capsys.readouterr().out == ""
    assert set(row) == set(result.input_columns)


# --- charts ------------------------------------------------------------------


def test_data_charts_save_files(tmp_path):
    """The four exploration charts should each write a non-empty image file."""
    df_num = _div_regression_signal()  # numeric: a, b, price
    df_cat = _div_mixed_classification()  # categorical: region; numeric: age
    kami.scatter(df_num, x="a", y="price", save=str(tmp_path / "s.png"))
    kami.hist(df_num, "a", save=str(tmp_path / "h.png"))
    kami.bar(df_cat, x="region", save=str(tmp_path / "b.png"))
    kami.bar(df_cat, x="region", y="age", save=str(tmp_path / "bm.png"))
    for name in ("s.png", "h.png", "b.png", "bm.png"):
        f = tmp_path / name
        assert f.exists() and f.stat().st_size > 0


def test_plot_predictions_regression_saves_file(tmp_path):
    df = _div_regression_signal()
    result = kami.train(df, target="price", explain="silent")
    out = tmp_path / "pred.png"
    kami.plot_predictions(result, save=str(out))
    assert out.exists() and out.stat().st_size > 0


def test_plot_predictions_classification_saves_file(tmp_path):
    df = _div_mixed_classification()
    result = kami.train(df, target="churn", explain="silent")
    out = tmp_path / "cm.png"
    kami.plot_predictions(result, save=str(out))
    assert out.exists() and out.stat().st_size > 0


def test_compare_models_saves_file(tmp_path):
    df = _div_regression_signal()
    a = kami.train(df, target="price", model="RandomForestRegressor", explain="silent")
    b = kami.train(df, target="price", model="Ridge", explain="silent")
    out = tmp_path / "cmp.png"
    kami.compare({"forest": a, "ridge": b}, save=str(out))
    assert out.exists() and out.stat().st_size > 0


def test_chart_with_unknown_column_errors():
    df = _div_regression_signal()
    with pytest.raises(ValueError, match="aren't in your data"):
        kami.scatter(df, x="does_not_exist", y="price")


def test_plot_predictions_needs_a_result():
    with pytest.raises(ValueError, match="kami.train"):
        kami.plot_predictions("not a result")


def test_compare_mixed_tasks_errors():
    """Comparing a regression model with a classification model is not meaningful."""
    reg = kami.train(_div_regression_signal(), target="price", explain="silent")
    clf = kami.train(_div_mixed_classification(), target="churn", explain="silent")
    with pytest.raises(ValueError, match="comparable"):
        kami.compare([reg, clf])


# --- data-quality audit ------------------------------------------------------


def _problem_df():
    """A dataset with one of each planted problem, for the audit to find."""
    rng = np.random.default_rng(7)
    n = 120
    sqft = rng.uniform(800, 3000, n)
    price = sqft * 200 + rng.normal(0, 12000, n)
    df = pd.DataFrame(
        {
            "house_id": [f"H{i:04d}" for i in range(n)],  # ID-like + high cardinality
            "sqft": sqft,
            "price_k": (price / 1000),  # ~perfect corr with price (leak)
            "country": ["USA"] * n,  # constant
            "price": price,
        }
    )
    df.loc[rng.choice(n, 15, replace=False), "sqft"] = np.nan  # missing
    return pd.concat([df, df.iloc[:5]], ignore_index=True)  # duplicates


def test_audit_flags_each_problem(capsys):
    kami.audit(_problem_df(), target="price")
    out = capsys.readouterr().out
    assert "MISSING VALUES" in out and "sqft" in out
    assert "DUPLICATE ROWS" in out
    assert "HIGH-CARDINALITY" in out
    assert "CONSTANT" in out and "country" in out
    assert "ID-LIKE" in out and "house_id" in out
    assert "POSSIBLE LEAKAGE" in out and "price_k" in out
    assert "SUMMARY" in out


def test_audit_clean_data_reports_no_problems(capsys):
    kami.audit(_div_regression_signal(), target="price")
    out = capsys.readouterr().out
    assert "no major data-quality problems" in out


def test_audit_unknown_target_errors():
    with pytest.raises(ValueError, match="no column called"):
        kami.audit(_div_regression_signal(), target="not_here")


def test_audit_lines_wrap(capsys):
    kami.audit(_problem_df(), target="price")
    longest = max(capsys.readouterr().out.split("\n"), key=len)
    assert len(longest) <= 100, f"audit line too long ({len(longest)}): {longest!r}"


# --- feature importance + extra charts --------------------------------------


def test_feature_importance_tree_saves_file(tmp_path):
    result = kami.train(_div_regression_signal(), target="price", explain="silent")
    out = tmp_path / "fi.png"
    kami.feature_importance(result, save=str(out))
    assert out.exists() and out.stat().st_size > 0


def test_feature_importance_linear_saves_file(tmp_path):
    result = kami.train(
        _div_regression_signal(), target="price", model="Ridge", explain="silent"
    )
    out = tmp_path / "fil.png"
    kami.feature_importance(result, save=str(out))
    assert out.exists() and out.stat().st_size > 0


def test_feature_importance_unsupported_model_errors():
    result = kami.train(
        _div_regression_signal(),
        target="price",
        model="KNeighborsRegressor",
        explain="silent",
    )
    with pytest.raises(ValueError, match="doesn't expose feature importances"):
        kami.feature_importance(result)


def test_heatmap_saves_file(tmp_path):
    out = tmp_path / "heat.png"
    kami.heatmap(_div_regression_signal(), save=str(out))
    assert out.exists() and out.stat().st_size > 0


def test_heatmap_needs_two_numeric_columns():
    df = pd.DataFrame({"only": [1, 2, 3], "text": ["a", "b", "c"]})
    with pytest.raises(ValueError, match="two numeric"):
        kami.heatmap(df)


def test_pie_saves_file(tmp_path):
    out = tmp_path / "pie.png"
    kami.pie(_div_mixed_classification(), "region", save=str(out))
    assert out.exists() and out.stat().st_size > 0


# --- the "df got overwritten to None" recovery path -------------------------


def test_none_data_in_audit_gives_recovery_message():
    """If df is None (commonly from df = kami.look(df)), say so and how to fix it."""
    with pytest.raises(ValueError, match="empty"):
        kami.audit(None, target="price")


def test_none_data_in_train_explains_the_overwrite_trap():
    with pytest.raises(ValueError, match="overwritten"):
        kami.train(None, target="price")


def test_none_data_in_look_is_caught():
    with pytest.raises(ValueError, match="empty"):
        kami.look(None)


def test_none_data_message_points_to_reload():
    """The recovery message must tell the user to reload with kami.load."""
    try:
        kami.train(None, target="x")
    except ValueError as e:
        assert "kami.load(" in str(e)


# --- score interpretation (verdict) -----------------------------------------


def test_interpret_score_regression_bands():
    assert kami._interpret_score("regression", 0.95)[0] == "Excellent"
    assert kami._interpret_score("regression", 0.80)[0] == "Strong"
    assert kami._interpret_score("regression", 0.60)[0] == "Moderate"
    assert kami._interpret_score("regression", 0.30)[0] == "Weak"
    assert kami._interpret_score("regression", -0.1)[0] == "No signal"


def test_interpret_score_classification_uses_baseline():
    # 93.7% accuracy is WEAK when the baseline is already 93.2%
    assert kami._interpret_score("classification", 0.937, 0.932)[0] == "Weak"
    # but strong when it clears a low baseline by a lot
    assert kami._interpret_score("classification", 0.92, 0.50)[0] == "Excellent"


def test_scorecard_includes_a_verdict(capsys):
    kami.train(_div_regression_signal(), target="price", explain="guide")
    out = capsys.readouterr().out
    assert "Verdict" in out


# --- recommend + report ------------------------------------------------------


def test_recommend_ranks_a_sensible_target(capsys):
    kami.recommend(_div_regression_signal())  # columns a, b, price
    out = capsys.readouterr().out
    assert "price" in out
    assert "kami.train(df, target=" in out


def test_rank_targets_skips_id_columns():
    df = pd.DataFrame(
        {
            "customer_id": range(200),  # ID-like -> not a target
            "amount": np.random.default_rng(0).normal(50, 5, 200),
        }
    )
    ranked = [col for col, _, _ in kami._rank_targets(df)]
    assert "customer_id" not in ranked
    assert "amount" in ranked


def test_report_summarizes_the_dataset(capsys):
    kami.report(_div_mixed_classification())  # age, region, premium, churn
    out = capsys.readouterr().out
    assert "Dataset report" in out
    assert "Size:" in out
    assert "Duplicate rows" in out
    assert "Likely columns to predict" in out


def test_recommend_and_report_reject_none_data():
    with pytest.raises(ValueError, match="empty"):
        kami.recommend(None)
    with pytest.raises(ValueError, match="empty"):
        kami.report(None)


# --- highlighted prediction output ------------------------------------------


def test_prediction_is_shown_in_a_highlighted_block(capsys):
    result = kami.train(_div_regression_signal(), target="price", explain="silent")
    capsys.readouterr()
    kami.predict(result, {"a": 1.0, "b": 50.0})
    out = capsys.readouterr().out
    assert "PREDICTION" in out
    assert "Predicted price" in out


def test_prediction_show_false_is_silent(capsys):
    result = kami.train(_div_regression_signal(), target="price", explain="silent")
    capsys.readouterr()
    preds = kami.predict(result, {"a": 1.0, "b": 50.0}, show=False)
    assert capsys.readouterr().out == ""
    assert len(preds) == 1


def test_classification_prediction_shows_confidence(capsys):
    result = kami.train(_div_mixed_classification(), target="churn", explain="silent")
    capsys.readouterr()
    kami.predict(result, {"age": 70, "region": "North", "premium": True})
    out = capsys.readouterr().out
    assert "PREDICTION" in out
    assert "Confidence" in out


# --- data cleaning -----------------------------------------------------------


def _messy_df():
    return pd.DataFrame(
        {
            "id": ["7129300520", "6414100192", "5631500400", "7129300520"],
            "date": [
                "20141013T000000",
                "20141209T000000",
                "20150225T000000",
                "20141013T000000",
            ],
            "price": [
                "221900",
                "538000",
                "1.225e+006",
                "221900",
            ],  # incl. scientific notation
            "note": ["  hi  ", " there", "x", "  hi  "],
            "all_empty": [np.nan, np.nan, np.nan, np.nan],
        }
    )


def test_clean_converts_text_numbers_and_dates(capsys):
    out_df = kami.clean(_messy_df(), apply=True)
    assert pd.api.types.is_numeric_dtype(out_df["price"])
    assert out_df["price"].iloc[2] == 1225000.0  # sci-notation parsed
    assert pd.api.types.is_datetime64_any_dtype(out_df["date"])
    printed = capsys.readouterr().out
    assert "Converted" in printed and "dates" in printed


def test_clean_removes_duplicates_and_empty_columns():
    out_df = kami.clean(_messy_df(), apply=True)
    assert "all_empty" not in out_df.columns  # empty column dropped
    assert len(out_df) == 3  # one exact duplicate removed


def test_clean_already_clean_says_so(capsys):
    kami.clean(pd.DataFrame({"a": [1, 2, 3], "b": [1.5, 2.5, 3.5]}), apply=True)
    assert "already looks tidy" in capsys.readouterr().out


# --- clean() is a recommender: it must not change anything -------------------


def test_clean_changes_nothing_by_default():
    """The whole promise of the new clean(). If this ever fails, a user who
    ran kami.clean(df) expecting a report has had their data altered."""
    df = _messy_df()
    before = df.copy()
    out = kami.clean(df)
    pd.testing.assert_frame_equal(df, before)
    pd.testing.assert_frame_equal(out, before)


def test_clean_says_it_changed_nothing(capsys):
    kami.clean(_messy_df())
    out = " ".join(capsys.readouterr().out.split())
    assert "has NOT been changed" in out


def test_clean_names_a_real_function_for_every_finding(capsys):
    """Every command clean() prints must exist. A recommender that recommends
    a function nobody wrote is worse than no recommender."""
    kami.clean(_messy_df())
    out = capsys.readouterr().out
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("df = kami.") or line.startswith("kami.fix"):
            name = line.split("kami.", 1)[1].split("(")[0]
            assert hasattr(kami, name), f"clean() suggested kami.{name}() which doesn't exist"


def test_clean_only_lists_what_this_data_actually_needs(capsys):
    """A checklist of things that are already fine is noise."""
    tidy = pd.DataFrame({"a": [1, 2, 3], "b": [1.5, 2.5, 3.5]})
    kami.clean(tidy)
    out = capsys.readouterr().out
    assert "Nothing to fix" in out
    assert "fix_spaces" not in out
    assert "drop_duplicates" not in out


def test_clean_suggested_workflow_actually_runs():
    """Run every step clean() recommends, in the order it recommends them."""
    df = _messy_df()
    kami.clean(df, explain="silent")
    df = kami.fix_column_names(df, explain="silent")
    df = kami.fix_missing_tokens(df, explain="silent")
    df = kami.fix_spaces(df, explain="silent")
    df = kami.fix_case(df, explain="silent")
    df = kami.fix_types(df, explain="silent")
    df = kami.drop_empty(df, explain="silent")
    df = kami.drop_duplicates(df, explain="silent")
    kami.check_outliers(df, explain="silent")
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0


# --- the individual cleaning steps ------------------------------------------


def test_fix_spaces_trims_and_collapses():
    df = pd.DataFrame({"city": ["  Boston ", "New    York", "Boston"]})
    out = kami.fix_spaces(df, explain="silent")
    assert list(out["city"]) == ["Boston", "New York", "Boston"]
    assert out["city"].nunique() == 2


def test_fix_spaces_leaves_original_alone():
    df = pd.DataFrame({"city": ["  Boston ", "Boston"]})
    before = df.copy()
    kami.fix_spaces(df, explain="silent")
    pd.testing.assert_frame_equal(df, before)


def test_fix_case_merges_variants():
    df = pd.DataFrame({"state": ["Texas", "texas", "TEXAS", "Ohio"]})
    out = kami.fix_case(df, style="lower", explain="silent")
    assert out["state"].nunique() == 2
    assert set(out["state"]) == {"texas", "ohio"}


def test_fix_case_styles():
    df = pd.DataFrame({"c": ["new york"]})
    assert kami.fix_case(df, style="title", explain="silent")["c"].iloc[0] == "New York"
    assert kami.fix_case(df, style="upper", explain="silent")["c"].iloc[0] == "NEW YORK"


def test_fix_case_rejects_a_bad_style():
    df = pd.DataFrame({"c": ["a"]})
    with pytest.raises(ValueError, match="lower"):
        kami.fix_case(df, style="sentence", explain="silent")


def test_fix_column_names_snake_cases_and_dedupes():
    df = pd.DataFrame([[1, 2, 3]], columns=[" Total Sales ", "Total Sales", "x"])
    out = kami.fix_column_names(df, explain="silent")
    assert list(out.columns) == ["total_sales", "total_sales_2", "x"]


def test_fix_column_names_trim_style_keeps_capitals():
    df = pd.DataFrame([[1]], columns=[" Total Sales "])
    out = kami.fix_column_names(df, style="trim", explain="silent")
    assert list(out.columns) == ["Total Sales"]


def test_fix_missing_tokens_makes_blanks_countable():
    df = pd.DataFrame({"a": ["1", "NA", "?", "unknown", "5"]})
    assert df["a"].isna().sum() == 0          # the whole problem
    out = kami.fix_missing_tokens(df, explain="silent")
    assert out["a"].isna().sum() == 3


def test_fix_missing_tokens_accepts_your_own():
    df = pd.DataFrame({"a": ["1", "geen", "5"]})
    out = kami.fix_missing_tokens(df, extra=["geen"], explain="silent")
    assert out["a"].isna().sum() == 1


def test_fix_types_converts_money_and_dates():
    df = pd.DataFrame({"price": ["$1,234.50", "$2,000", "$900"],
                       "date": ["2024-01-01", "2024-02-01", "2024-03-01"]})
    out = kami.fix_types(df, explain="silent")
    assert pd.api.types.is_numeric_dtype(out["price"])
    assert out["price"].iloc[0] == 1234.50
    assert pd.api.types.is_datetime64_any_dtype(out["date"])


def test_fix_types_refuses_to_wreck_a_real_text_column():
    """Converting a mostly-text column would turn the rest into blanks."""
    df = pd.DataFrame({"note": ["1", "2", "hello", "world", "goodbye"]})
    out = kami.fix_types(df, explain="silent")
    assert not pd.api.types.is_numeric_dtype(out["note"])


def test_drop_empty_removes_only_completely_blank():
    df = pd.DataFrame({"a": [1, np.nan, np.nan], "b": [np.nan, np.nan, np.nan],
                       "c": [1, 2, np.nan]})
    out = kami.drop_empty(df, explain="silent")
    assert "b" not in out.columns          # entirely blank column
    assert len(out) == 2                   # last row was entirely blank
    assert out["a"].isna().sum() == 1      # partial gap survives


def test_drop_duplicates_subset():
    df = pd.DataFrame({"email": ["a@x.com", "a@x.com", "b@x.com"],
                       "seen": [1, 2, 3]})
    assert len(kami.drop_duplicates(df, explain="silent")) == 3
    assert len(kami.drop_duplicates(df, subset=["email"], explain="silent")) == 2


def test_check_outliers_reports_and_changes_nothing(capsys):
    df = pd.DataFrame({"x": list(range(50)) + [100000]})
    before = df.copy()
    assert kami.check_outliers(df) is None
    pd.testing.assert_frame_equal(df, before)
    out = capsys.readouterr().out
    assert "changes nothing" in out or "Nothing was changed" in out


def test_check_outliers_says_keep_it_is_usually_the_answer(capsys):
    df = pd.DataFrame({"x": list(range(50)) + [100000]})
    kami.check_outliers(df)
    out = " ".join(capsys.readouterr().out.split())
    assert "KEEP IT" in out


def test_cleaning_steps_reject_a_column_that_does_not_exist():
    df = pd.DataFrame({"a": ["x"]})
    with pytest.raises(ValueError, match="nope"):
        kami.fix_spaces(df, columns=["nope"], explain="silent")


@pytest.mark.parametrize("dtype", ["object", "string", None])
def test_cleaning_steps_work_on_every_pandas_text_dtype(dtype):
    """pandas spells a text column three ways - object, 'string', and (as of
    3.0) 'str'. A guard that misses one makes every cleaning step skip the
    column silently and report that nothing needed fixing. That shipped twice.
    """
    raw = ["  Texas ", "TEXAS", "NA"]
    s = pd.Series(raw) if dtype is None else pd.Series(raw, dtype=dtype)
    df = pd.DataFrame({"state": s})

    assert kami._is_text_series(df["state"]), f"{df['state'].dtype} not seen as text"

    spaced = kami.fix_spaces(df, explain="silent")
    assert spaced["state"].iloc[0] == "Texas"

    cased = kami.fix_case(spaced, style="lower", explain="silent")
    assert cased["state"].iloc[0] == "texas"
    assert cased["state"].iloc[1] == "texas"

    blanked = kami.fix_missing_tokens(cased, explain="silent")
    assert blanked["state"].isna().sum() == 1


@pytest.mark.parametrize("dtype", ["object", "string", None])
def test_clean_finds_problems_on_every_text_dtype(dtype, capsys):
    """The report has to see the same problems the fixers can fix."""
    raw = ["  Texas ", "TEXAS", "NA"]
    s = pd.Series(raw) if dtype is None else pd.Series(raw, dtype=dtype)
    kami.clean(pd.DataFrame({"state": s}))
    out = capsys.readouterr().out
    assert "Nothing to fix" not in out, f"clean() saw no problems on {s.dtype}"
    assert "fix_spaces" in out
    assert "fix_missing_tokens" in out


def test_numbers_and_dates_are_never_treated_as_text():
    """The other half of the guard: _is_text_series must not claim a number."""
    df = pd.DataFrame({
        "n": [1, 2, 3],
        "f": [1.5, 2.5, 3.5],
        "b": [True, False, True],
        "d": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"]),
    })
    for col in df.columns:
        assert not kami._is_text_series(df[col]), f"{col} wrongly seen as text"


def test_cleaning_steps_accept_one_column_as_a_string():
    """columns='city' is what a beginner writes. It should work."""
    df = pd.DataFrame({"city": [" Boston "], "other": [" x "]})
    out = kami.fix_spaces(df, columns="city", explain="silent")
    assert out["city"].iloc[0] == "Boston"
    assert out["other"].iloc[0] == " x "      # untouched, as asked


def test_clean_output_trains_successfully():
    """The whole point: a cleaned messy dataset should train without complaint."""
    rng = np.random.default_rng(3)
    n = 120
    sqft = rng.uniform(800, 3000, n)
    price = sqft * 200 + rng.normal(0, 12000, n)
    messy = pd.DataFrame(
        {
            "sqft": [str(int(v)) for v in sqft],  # numbers stored as text
            "waterfront": [str(int(b)) for b in (rng.random(n) > 0.5)],
            "price": [str(int(p)) for p in price],  # target stored as text
        }
    )
    cleaned = kami.clean(messy, apply=True, explain="silent")
    assert pd.api.types.is_numeric_dtype(cleaned["price"])
    result = kami.train(cleaned, target="price", explain="silent")
    assert result.score is not None


def test_clean_rejects_none():
    with pytest.raises(ValueError, match="empty"):
        kami.clean(None)


# --- automated model comparison (bakeoff) -----------------------------------


def test_bakeoff_regression_ranks_and_returns_a_winner(capsys):
    best = kami.bakeoff(_div_regression_signal(), target="price", explain="guide")
    out = capsys.readouterr().out
    assert "MODEL BAKEOFF" in out
    assert "Winner" in out
    assert isinstance(best, kami.KamiResult)
    assert best.task == "regression"
    assert best.score is not None


def test_bakeoff_classification_ranks_and_returns_a_winner(capsys):
    best = kami.bakeoff(_div_mixed_classification(), target="churn", explain="guide")
    out = capsys.readouterr().out
    assert "MODEL BAKEOFF" in out
    assert "Winner" in out
    assert isinstance(best, kami.KamiResult)
    assert best.task == "classification"


def test_bakeoff_winner_is_usable_for_prediction():
    best = kami.bakeoff(_div_regression_signal(), target="price", explain="silent")
    preds = best.predict({"a": 1.0, "b": 50.0}, show=False)
    assert len(preds) == 1


def test_bakeoff_winner_has_the_top_score():
    """The returned winner should be the highest-scoring candidate."""
    df = _div_regression_signal()
    best = kami.bakeoff(df, target="price", explain="silent")
    # a plain LinearRegression should not beat the declared winner
    lin = kami.train(df, target="price", model="LinearRegression", explain="silent")
    assert best.score >= lin.score - 1e-9


def test_bakeoff_needs_a_target():
    with pytest.raises(ValueError, match="column you want to predict"):
        kami.bakeoff(_div_regression_signal())


def test_bakeoff_unknown_target_errors():
    with pytest.raises(ValueError, match="no column called"):
        kami.bakeoff(_div_regression_signal(), target="nope")


def test_bakeoff_rejects_none():
    with pytest.raises(ValueError, match="empty"):
        kami.bakeoff(None, target="price")


# --- bakeoff: the full metric table, not just one number --------------------


def _div_imbalanced_classification():
    """Lopsided classes: ~92% 'no'. Accuracy flatters a model that never says 'yes'."""
    rng = np.random.default_rng(21)
    n = 400
    score = rng.normal(0, 1, n)
    noise = rng.normal(0, 1, n)
    fraud = np.where(score > 1.75, "yes", "no")
    return pd.DataFrame({"score": score, "noise": noise, "fraud": fraud})


def test_bakeoff_classification_shows_precision_recall_f1(capsys):
    kami.bakeoff(_div_mixed_classification(), target="churn", explain="guide")
    out = capsys.readouterr().out
    assert "Precision" in out
    assert "Recall" in out
    assert "F1" in out


def test_bakeoff_regression_shows_r2_mae_rmse(capsys):
    kami.bakeoff(_div_regression_signal(), target="price", explain="guide")
    out = capsys.readouterr().out
    assert "R2" in out
    assert "MAE" in out
    assert "RMSE" in out


def test_extra_metrics_works_with_text_labels():
    """precision/recall/f1 must survive 'yes'/'no' labels, not just 0/1."""
    r = kami.train(_div_mixed_classification(), target="churn", explain="silent")
    mets = kami._extra_metrics(r)
    for key in ("accuracy", "precision", "recall", "f1"):
        assert key in mets, f"{key} missing for text labels"
        assert 0.0 <= mets[key] <= 1.0


def test_extra_metrics_includes_roc_auc_when_probabilities_exist():
    r = kami.train(
        _div_mixed_classification(),
        target="churn",
        model="RandomForestClassifier",
        explain="silent",
    )
    mets = kami._extra_metrics(r)
    assert "roc_auc" in mets
    assert 0.0 <= mets["roc_auc"] <= 1.0


def test_extra_metrics_regression_keys():
    r = kami.train(_div_regression_signal(), target="price", explain="silent")
    mets = kami._extra_metrics(r)
    assert set(mets) == {"r2", "mae", "rmse"}
    assert mets["rmse"] >= mets["mae"] - 1e-9  # RMSE can never be below MAE


def test_bakeoff_auto_switches_to_f1_when_classes_are_lopsided(capsys):
    kami.bakeoff(_div_imbalanced_classification(), target="fraud", explain="guide")
    out = capsys.readouterr().out
    assert "ranked by f1" in out
    # kami word-wraps its prose, so a phrase can straddle a line break. Collapse
    # whitespace before matching, or the assertion breaks on wrapping alone.
    flat = " ".join(out.split())
    assert "would flatter" in flat  # it explains WHY it switched


def test_bakeoff_rank_by_choice_is_respected(capsys):
    kami.bakeoff(
        _div_mixed_classification(), target="churn", rank_by="recall", explain="guide"
    )
    out = capsys.readouterr().out
    assert "ranked by recall" in out


def test_bakeoff_rank_by_winner_really_is_top_on_that_metric():
    df = _div_mixed_classification()
    best = kami.bakeoff(df, target="churn", rank_by="f1", explain="silent")
    winner_f1 = kami._extra_metrics(best)["f1"]
    for name in ("LogisticRegression", "GaussianNB", "DecisionTreeClassifier"):
        other = kami.train(df, target="churn", model=name, explain="silent")
        assert winner_f1 >= kami._extra_metrics(other)["f1"] - 1e-9


def test_bakeoff_lower_is_better_metric_ranks_ascending():
    """RMSE is a loss: the winner must have the SMALLEST value, not the largest."""
    df = _div_regression_signal()
    best = kami.bakeoff(df, target="price", rank_by="rmse", explain="silent")
    winner_rmse = kami._extra_metrics(best)["rmse"]
    for name in ("LinearRegression", "DecisionTreeRegressor"):
        other = kami.train(df, target="price", model=name, explain="silent")
        assert winner_rmse <= kami._extra_metrics(other)["rmse"] + 1e-9


def test_bakeoff_bad_rank_by_errors():
    with pytest.raises(ValueError, match="isn't a"):
        kami.bakeoff(_div_regression_signal(), target="price", rank_by="accuracy")


def test_bakeoff_unknown_model_errors():
    with pytest.raises(ValueError, match="doesn't know"):
        kami.bakeoff(_div_regression_signal(), target="price", models=["NoSuchModel"])


def test_bakeoff_can_race_a_chosen_shortlist(capsys):
    kami.bakeoff(
        _div_regression_signal(),
        target="price",
        models=["LinearRegression", "Ridge"],
        explain="guide",
    )
    out = capsys.readouterr().out
    assert "LinearRegression" in out
    assert "Ridge" in out
    assert "RandomForestRegressor" not in out


def test_bakeoff_medals_can_be_turned_off(capsys):
    kami.bakeoff(
        _div_regression_signal(), target="price", medals=False, explain="guide"
    )
    out = capsys.readouterr().out
    assert "1st" not in out
    assert "MODEL BAKEOFF" in out  # the table still prints


def test_bakeoff_silent_prints_nothing(capsys):
    kami.bakeoff(_div_regression_signal(), target="price", explain="silent")
    assert capsys.readouterr().out.strip() == ""


def test_bakeoff_teacher_explains_each_metric(capsys):
    kami.bakeoff(_div_mixed_classification(), target="churn", explain="teacher")
    out = capsys.readouterr().out
    assert "how often it was right overall" in out


# --- preprocessing consolidation (train/predict no longer drift) ------------


def test_training_stores_imputation_for_every_input_column():
    result = kami.train(_div_regression_signal(), target="price", explain="silent")
    assert set(result._impute) == set(result.input_columns)


def test_predict_fills_blanks_with_training_values_not_new_data():
    """A blank in a new row must be filled with the TRAINING median, not recomputed."""
    rng = np.random.default_rng(0)
    n = 200
    sqft = rng.uniform(800, 3000, n)
    df = pd.DataFrame({"sqft": sqft, "price": sqft * 200 + rng.normal(0, 5000, n)})
    result = kami.train(df, target="price", explain="silent")
    blank = float(result.predict({"sqft": float("nan")}, show=False)[0])
    explicit = float(
        result.predict({"sqft": float(df["sqft"].median())}, show=False)[0]
    )
    assert abs(blank - explicit) < 1e-6  # identical -> no train/predict drift


def test_predict_still_works_with_text_columns_after_refactor():
    """End-to-end predict with encoded text columns should be unchanged."""
    result = kami.train(_div_mixed_classification(), target="churn", explain="silent")
    preds = result.predict({"age": 70, "region": "North", "premium": True}, show=False)
    assert len(preds) == 1


# --- cross-validation, summary(), and wrapped narration ---------------------


def test_cross_validation_reports_folds_and_average():
    df = _div_regression_signal()
    result = kami.train(df, target="price", validate="cross", explain="silent")
    assert result.validation == "cross"
    assert result.n_folds == 5
    assert result.score is not None


def test_cross_validation_output_shows_each_fold(capsys):
    kami.train(
        _div_regression_signal(), target="price", validate="cross", explain="guide"
    )
    out = capsys.readouterr().out
    assert "cross-validation" in out
    assert "SCORE ON EACH FOLD" in out
    assert "Fold 1" in out


def test_holdout_is_still_the_default():
    result = kami.train(_div_regression_signal(), target="price", explain="silent")
    assert result.validation == "holdout"
    assert result.n_folds is None


def test_bad_validate_value_is_rejected():
    with pytest.raises(ValueError, match="validate must be"):
        kami.train(_div_regression_signal(), target="price", validate="kfold")


def test_cross_validated_model_can_predict():
    result = kami.train(
        _div_regression_signal(), target="price", validate="cross", explain="silent"
    )
    assert len(result.predict({"a": 1.0, "b": 50.0}, show=False)) == 1


def test_summary_reports_how_the_model_was_built(capsys):
    result = kami.train(_div_regression_signal(), target="price", explain="silent")
    result.summary()
    out = capsys.readouterr().out
    assert "MODEL SUMMARY" in out
    assert "price" in out
    assert "Validation" in out
    assert "Random state" in out


def test_encoding_explanation_lines_are_wrapped(capsys):
    """The one-hot encoding teacher note must not run off the screen."""
    kami.train(_div_mixed_classification(), target="churn", explain="teacher")
    out = capsys.readouterr().out
    for line in out.split("\n"):
        if "One-hot encoding" in line or "Models do maths" in line:
            assert len(line) <= 100, f"unwrapped prose line: {line!r}"


# --- model lessons (kami.learn) ---------------------------------------------


def test_learn_menu_lists_models(capsys):
    kami.learn()
    out = capsys.readouterr().out
    assert "Random Forest" in out
    assert "Logistic Regression" in out
    assert "kami.learn(" in out


def test_learn_specific_model_shows_sections(capsys):
    kami.learn("RandomForest")
    out = capsys.readouterr().out
    assert "KAMI ACADEMY" in out
    assert "THE IDEA" in out
    assert "HOW IT WORKS" in out
    assert "MAYBE NOT WHEN" in out
    assert "TRY IT" in out


def test_learn_accepts_aliases_and_sklearn_names(capsys):
    kami.learn("KNeighborsClassifier")
    assert "nearest-neighbors" in capsys.readouterr().out.lower()
    kami.learn("rf")
    assert "random forest" in capsys.readouterr().out.lower()


def test_learn_unknown_model_errors():
    with pytest.raises(ValueError, match="don't have a lesson"):
        kami.learn("xgboost")


# --- tabular foundation models (TabPFN) : explainer lesson ------------------


def test_tabpfn_lesson_is_in_the_menu(capsys):
    kami.learn()
    out = capsys.readouterr().out
    assert "TabPFN" in out


def test_tabpfn_lesson_shows_the_usual_sections(capsys):
    kami.learn("TabPFN")
    out = capsys.readouterr().out
    assert "KAMI ACADEMY" in out
    assert "THE IDEA" in out
    assert "HOW IT WORKS" in out
    assert "GOOD FIT WHEN" in out
    assert "MAYBE NOT WHEN" in out


def test_tabpfn_lesson_is_honest_about_not_shipping_it(capsys):
    kami.learn("TabPFN")
    out = capsys.readouterr().out
    flat = " ".join(out.split())
    # it must not pretend to be a kami model
    assert "WHERE TO START" in out
    assert "TRY IT" not in out
    assert "WORTH KNOWING" in out
    assert "pip install tabpfn" in flat


def test_tabpfn_lesson_accepts_aliases(capsys):
    for alias in ("tabfm", "pfn", "foundation model", "TabICL"):
        kami.learn(alias)
        assert "TabPFN" in capsys.readouterr().out, alias


# --- histogram boosting: the fast booster for big tables --------------------


def test_hist_boosting_is_a_known_model_for_both_tasks():
    assert "HistGradientBoostingRegressor" in kami._MODELS_BY_NAME["regression"]
    assert "HistGradientBoostingClassifier" in kami._MODELS_BY_NAME["classification"]


def test_models_menu_lists_hist_boosting(capsys):
    kami.models("regression")
    assert "HistGradientBoostingRegressor" in capsys.readouterr().out


def test_hist_boosting_trains_end_to_end():
    r = kami.train(
        _div_regression_signal(),
        target="price",
        model="HistGradientBoostingRegressor",
        explain="silent",
    )
    assert r.score is not None
    assert r.model_name


def test_hist_boosting_lesson_maps_to_the_boosting_lesson(capsys):
    kami.learn("HistGradientBoostingRegressor")
    assert "Gradient Boosting" in capsys.readouterr().out


def test_small_tables_keep_the_plain_booster():
    """Below the size threshold there's nothing to gain, so don't swap."""
    models, note = kami._pick_boosting(kami._BAKEOFF_MODELS["regression"], 500)
    assert "GradientBoostingRegressor" in models
    assert "HistGradientBoostingRegressor" not in models
    assert note is None


def test_big_tables_swap_in_the_fast_booster():
    models, note = kami._pick_boosting(
        kami._BAKEOFF_MODELS["classification"], kami._BIG_TABLE_ROWS + 1
    )
    assert "HistGradientBoostingClassifier" in models
    assert "GradientBoostingClassifier" not in models
    assert note and "quicker" in note  # and it explains itself


def test_boosting_swap_keeps_every_other_model():
    base = kami._BAKEOFF_MODELS["regression"]
    models, _ = kami._pick_boosting(base, kami._BIG_TABLE_ROWS + 1)
    assert len(models) == len(base)
    for name in base:
        if name != "GradientBoostingRegressor":
            assert name in models


def test_bakeoff_explicit_model_list_is_never_swapped(capsys):
    """An explicit models=[...] must be raced exactly as asked, whatever the size."""
    kami.bakeoff(
        _div_regression_signal(),
        target="price",
        models=["GradientBoostingRegressor"],
        explain="guide",
    )
    out = capsys.readouterr().out
    assert "GradientBoostingRegressor" in out
    assert "HistGradientBoosting" not in out


# --- bakeoff must not congratulate itself for finding nothing ----------------


def _needle_in_haystack_df():
    """Lopsided classification with NO signal: the rare answer is assigned at
    random, so no model can ever predict it. Every model will score f1 = 0 by
    just answering 'no' every time - which is exactly the situation that fooled
    us on real data, dressed up as 'Winner - LogisticRegression (f1 = 0.0%)'."""
    rng = np.random.default_rng(7)
    n = 400
    return pd.DataFrame(
        {
            "feature_a": rng.normal(0, 1, n),
            "feature_b": rng.normal(0, 1, n),
            "feature_c": rng.integers(0, 5, n),
            # ~8% rare, unrelated to every feature above
            "won": np.where(rng.random(n) < 0.08, "Yes", "No"),
        }
    )


def test_bakeoff_refuses_to_name_a_winner_when_nothing_was_found(capsys):
    kami.bakeoff(_needle_in_haystack_df(), target="won", rank_by="f1", explain="guide")
    flat = " ".join(capsys.readouterr().out.split())
    assert "NO MODEL FOUND ANYTHING" in flat
    assert "There is no winner here" in flat


def test_bakeoff_does_not_explain_why_a_zero_scoring_model_won(capsys):
    """The original bug: 'Why it likely won: it found a straight-line
    relationship in your data' printed under an f1 of 0.0%."""
    kami.bakeoff(_needle_in_haystack_df(), target="won", rank_by="f1", explain="guide")
    flat = " ".join(capsys.readouterr().out.split())
    assert "Why it likely won" not in flat
    assert "Winner -" not in flat


def test_bakeoff_suggests_class_weight_when_nothing_was_found(capsys):
    """A dead end isn't useful without a way out of it."""
    kami.bakeoff(_needle_in_haystack_df(), target="won", rank_by="f1", explain="guide")
    flat = " ".join(capsys.readouterr().out.split())
    assert "class_weight" in flat


def test_bakeoff_names_the_rare_answer_when_nothing_was_found(capsys):
    kami.bakeoff(_needle_in_haystack_df(), target="won", rank_by="f1", explain="guide")
    flat = " ".join(capsys.readouterr().out.split())
    assert "'Yes'" in flat  # the rare category, quoted back to the user


def test_found_nothing_warning_replaces_the_weaker_baseline_caveat(capsys):
    """Two warnings would muddle the message - the stronger one must win."""
    kami.bakeoff(_needle_in_haystack_df(), target="won", rank_by="f1", explain="guide")
    flat = " ".join(capsys.readouterr().out.split())
    assert "NO MODEL FOUND ANYTHING" in flat
    assert "barely beats" not in flat


def test_bakeoff_still_returns_a_usable_model_when_nothing_was_found():
    """Refusing to crown a winner must not break the return contract."""
    champ = kami.bakeoff(
        _needle_in_haystack_df(), target="won", rank_by="f1", explain="silent"
    )
    assert champ is not None
    assert hasattr(champ, "bakeoff_table")
    assert len(champ.bakeoff_table) >= 2


def test_found_nothing_warning_respects_silent_mode(capsys):
    kami.bakeoff(_needle_in_haystack_df(), target="won", rank_by="f1", explain="silent")
    assert capsys.readouterr().out.strip() == ""


def test_a_normal_race_still_names_a_winner(capsys):
    """The guard must not fire on data that genuinely has signal - otherwise
    we've traded one wrong answer for another."""
    kami.bakeoff(_classification_df(), target="signed_up", explain="guide")
    flat = " ".join(capsys.readouterr().out.split())
    assert "Winner -" in flat
    assert "NO MODEL FOUND ANYTHING" not in flat


def test_zero_r2_keeps_its_own_regression_message(capsys):
    """R2 = 0 means 'no better than the mean', not 'found nothing' - it has its
    own wording and must not be hijacked by the new guard."""
    rng = np.random.default_rng(3)
    noise = pd.DataFrame(
        {
            "a": rng.normal(0, 1, 300),
            "b": rng.normal(0, 1, 300),
            "price": rng.normal(100, 10, 300),  # unrelated to a and b
        }
    )
    kami.bakeoff(noise, target="price", rank_by="r2", explain="guide")
    flat = " ".join(capsys.readouterr().out.split())
    assert "NO MODEL FOUND ANYTHING" not in flat


# --- champ.bakeoff_table: the race as plain data -----------------------------


def test_bakeoff_table_is_attached_to_the_winner():
    champ = kami.bakeoff(_classification_df(), target="signed_up", explain="silent")
    assert hasattr(champ, "bakeoff_table")
    assert isinstance(champ.bakeoff_table, list)
    assert len(champ.bakeoff_table) >= 2  # a race needs runners


def test_bakeoff_table_rows_are_flat_plain_dicts():
    """lana consumes plain records, so every value must be a scalar - no nested
    dicts, and above all no trained model objects riding along."""
    champ = kami.bakeoff(_classification_df(), target="signed_up", explain="silent")
    for row in champ.bakeoff_table:
        assert isinstance(row, dict)
        for key, value in row.items():
            assert isinstance(key, str)
            assert value is None or isinstance(
                value, (str, int, float)
            ), f"{key} holds a {type(value).__name__}, which lana can't rank"


def test_bakeoff_table_has_model_time_and_interpretability():
    champ = kami.bakeoff(_classification_df(), target="signed_up", explain="silent")
    row = champ.bakeoff_table[0]
    assert isinstance(row["model"], str)
    assert row["train_seconds"] >= 0
    assert 1 <= row["interpretability"] <= 5


def test_bakeoff_table_is_ordered_best_first():
    """Row 0 must be the winner kami announced, not just any model."""
    df = _classification_df()
    champ = kami.bakeoff(df, target="signed_up", rank_by="accuracy", explain="silent")
    values = [r["accuracy"] for r in champ.bakeoff_table if r["accuracy"] is not None]
    assert values == sorted(values, reverse=True)


def test_bakeoff_table_orders_ascending_for_lower_is_better():
    champ = kami.bakeoff(
        _div_regression_signal(), target="price", rank_by="mae", explain="silent"
    )
    values = [r["mae"] for r in champ.bakeoff_table if r["mae"] is not None]
    assert values == sorted(values)  # lower MAE is better, so ascending


def test_bakeoff_table_covers_only_models_that_trained():
    champ = kami.bakeoff(
        _classification_df(),
        target="signed_up",
        models=["LogisticRegression", "RandomForestClassifier"],
        explain="silent",
    )
    names = [r["model"] for r in champ.bakeoff_table]
    assert sorted(names) == ["LogisticRegression", "RandomForestClassifier"]


def test_interpretability_ranks_linear_above_boosting():
    """The scores are judgements, but the ORDERING has to be defensible: a
    linear model you can read off as coefficients must not score below a
    gradient-boosted ensemble."""
    assert kami._bakeoff_interpretability(
        "LogisticRegression"
    ) > kami._bakeoff_interpretability("GradientBoostingClassifier")
    assert kami._bakeoff_interpretability(
        "DecisionTreeClassifier"
    ) > kami._bakeoff_interpretability("RandomForestClassifier")


def test_interpretability_of_unknown_model_is_middling():
    """An unrecognised model must be neither flattered nor punished."""
    assert kami._bakeoff_interpretability("SomeModelKamiHasNeverHeardOf") == 3


def test_bakeoff_table_feeds_lana_rank_end_to_end():
    """The whole point: kami's race becomes a lana decision with no glue code."""
    from ablevlabs import lana

    champ = kami.bakeoff(_classification_df(), target="signed_up", explain="silent")
    ranked = lana.rank(
        champ.bakeoff_table,
        priority={"accuracy": 5, "train_seconds": 2, "interpretability": 3},
        lower_better=["train_seconds"],
    )
    assert ranked["winner"]
    assert len(ranked["ranking"]) == len(champ.bakeoff_table)
    # lana's _NAME_KEYS already covers "model", so every entry is labelled with
    # its real model name rather than a generic "Item 1" - no aliases needed.
    labels = {e["name"] for e in ranked["ranking"]}
    assert labels == {r["model"] for r in champ.bakeoff_table}


def test_lana_can_reach_a_different_verdict_than_rank_by():
    """The reason this pairing earns its keep: weighting cost and readability
    alongside accuracy is ALLOWED to pick a different model than raw accuracy
    would. If it could never disagree, it would be decoration."""
    from ablevlabs import lana

    # a deliberately lopsided decision: readability matters most, accuracy least
    rows = [
        {
            "model": "LogisticRegression",
            "accuracy": 0.81,
            "train_seconds": 0.2,
            "interpretability": 5,
        },
        {
            "model": "GradientBoosting",
            "accuracy": 0.84,
            "train_seconds": 9.0,
            "interpretability": 1,
        },
    ]
    by_accuracy = lana.rank(rows, priority={"accuracy": 5})
    by_shipping = lana.rank(
        rows,
        priority={"accuracy": 1, "train_seconds": 4, "interpretability": 5},
        lower_better=["train_seconds"],
    )
    assert by_accuracy["winner"] == "GradientBoosting"
    assert by_shipping["winner"] == "LogisticRegression"


def test_bakeoff_teacher_mode_mentions_the_table(capsys):
    kami.bakeoff(_classification_df(), target="signed_up", explain="teacher")
    flat = " ".join(capsys.readouterr().out.split())
    assert "bakeoff_table" in flat


# --- plain-English feature importance ---------------------------------------


def test_feature_importance_text_ranks_columns(capsys):
    result = kami.train(_div_regression_signal(), target="price", explain="silent")
    kami.feature_importance(result, chart=False)
    out = capsys.readouterr().out
    assert "WHICH COLUMNS MATTER MOST" in out
    assert "influence" in out
    assert "most associated with" in out


def test_feature_importance_linear_shows_direction(capsys):
    """Ridge is standardized before fitting, so its coefficients ARE
    comparable and can carry a direction marker."""
    result = kami.train(
        _div_regression_signal(), target="price", model="Ridge", explain="silent"
    )
    kami.feature_importance(result, chart=False)
    out = capsys.readouterr().out
    assert "(+" in out or "(-" in out  # direction markers for linear models


def test_feature_importance_says_the_coefficients_are_standardized(capsys):
    """The wording matters as much as the number. A reader has to know these
    are per-standard-deviation effects, not raw per-unit ones."""
    result = kami.train(
        _div_regression_signal(), target="price", model="Ridge", explain="silent"
    )
    kami.feature_importance(result, chart=False)
    out = capsys.readouterr().out
    assert "standardized" in out.lower()
    assert "standard deviation" in out.lower()


def test_unscaled_coefficients_are_refused_rather_than_ranked():
    """The bug this replaced.

    Plain LinearRegression is fitted on columns in their original units, so
    one coefficient may be 'per dollar' and the next 'per year'. Ranking them
    against each other says a column is more important when all that changed
    was the measurement unit.

    Kami refuses instead of printing the ranking with a caveat underneath -
    the ranking IS the claim, and a disclaimer below it doesn't unmake it.
    Same instinct as refusing to crown a bakeoff winner that found nothing.
    """
    result = kami.train(
        _div_regression_signal(),
        target="price",
        model="LinearRegression",
        explain="silent",
    )
    with pytest.raises(ValueError, match="original units"):
        kami.feature_importance(result, chart=False)


def test_the_refusal_tells_you_what_to_do_instead():
    """A refusal without a way forward is just a wall."""
    result = kami.train(
        _div_regression_signal(),
        target="price",
        model="LinearRegression",
        explain="silent",
    )
    try:
        kami.feature_importance(result, chart=False)
    except ValueError as e:
        message = str(e)
    assert "Ridge" in message
    assert "RandomForestRegressor" in message


# --- column types: plain English AND the real term -------------------------


def test_look_shows_both_the_plain_and_technical_type(capsys):
    """Kami's job is to make you productive today and fluent tomorrow. The
    plain label makes the column make sense; the real term is what every
    tutorial, error message and colleague will call it."""
    kami.look(_div_regression_signal(), target="price")
    out = " ".join(capsys.readouterr().out.split())
    assert "(float)" in out or "(integer)" in out


def test_technical_dtype_names_are_the_standard_ones():
    assert kami._technical_dtype(pd.Series([1, 2, 3])) == "integer"
    assert kami._technical_dtype(pd.Series([1.5, 2.5])) == "float"
    assert kami._technical_dtype(pd.Series([True, False])) == "boolean"
    # Text is 'object' on older pandas and 'string' on newer. Either is right;
    # what matters is that it reports what df.dtypes will actually show you.
    assert kami._technical_dtype(pd.Series(["a", "b"])) in ("object (text)", "string")
    assert (
        kami._technical_dtype(pd.Series(pd.to_datetime(["2026-01-01", "2026-01-02"])))
        == "datetime"
    )


def test_a_float_of_whole_numbers_reads_plain_but_reports_float():
    """The gap worth teaching early: 3.0 looks like a whole number and is
    still a float. The plain label describes what you SEE, the technical one
    what it IS."""
    s = pd.Series([1.0, 2.0, 3.0])
    assert kami._plain_dtype(s) == "whole numbers"
    assert kami._technical_dtype(s) == "float"


def test_long_column_names_are_truncated_not_just_padded():
    """Padding alone let one 60-character name knock every other row out of
    alignment, and blew the line-width budget once the type was added."""
    df = pd.DataFrame(
        {"a_really_extremely_long_column_name_here": [1, 2, 3], "b": [4, 5, 6]}
    )
    lines = kami._column_profile(df)
    assert all(len(l) <= 100 for l in lines), [l for l in lines if len(l) > 100]
    assert any("…" in l for l in lines)


def test_look_explains_the_bracketed_term(capsys):
    """Jargon dropped in without explanation is worse than no jargon."""
    kami.look(_div_regression_signal(), target="price")
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "what a data scientist would call it" in out


def test_look_warns_when_whole_looking_numbers_are_floats(capsys):
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [10.0, 20.0, 30.0, 40.0]})
    kami.look(df, target="b")
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "still be a float" in out


# --- reproducibility -------------------------------------------------------
#
# Every model must give the same answer twice from the same seed. Six of them
# take no random_state at all (LinearRegression, RidgeCV, KNeighbors*, SVR,
# GaussianNB) because they have no randomness to seed - passing one would
# raise TypeError. What matters isn't whether the parameter exists, it's
# whether the RESULT is repeatable, so that's what these check.


_ALL_REGRESSION = [
    "LinearRegression",
    "Ridge",
    "Lasso",
    "KNeighborsRegressor",
    "SVR",
    "DecisionTreeRegressor",
    "RandomForestRegressor",
    "GradientBoostingRegressor",
    "HistGradientBoostingRegressor",
    "MLPRegressor",
]
_ALL_CLASSIFICATION = [
    "LogisticRegression",
    "GaussianNB",
    "KNeighborsClassifier",
    "SVC",
    "DecisionTreeClassifier",
    "RandomForestClassifier",
    "GradientBoostingClassifier",
    "HistGradientBoostingClassifier",
    "MLPClassifier",
]


@pytest.mark.parametrize("model", _ALL_REGRESSION)
def test_every_regression_model_repeats_exactly(model):
    df = _div_regression_signal()
    a = kami.train(df, target="price", model=model, explain="silent", random_state=42)
    b = kami.train(df, target="price", model=model, explain="silent", random_state=42)
    assert a.score == b.score, f"{model} is not reproducible"


@pytest.mark.parametrize("model", _ALL_CLASSIFICATION)
def test_every_classification_model_repeats_exactly(model):
    df = _classification_df()
    a = kami.train(
        df, target="signed_up", model=model, explain="silent", random_state=42
    )
    b = kami.train(
        df, target="signed_up", model=model, explain="silent", random_state=42
    )
    assert a.score == b.score, f"{model} is not reproducible"


def test_every_model_accepts_a_random_state_without_erroring():
    """The parameter must be safe to pass for ALL of them, whether or not the
    underlying estimator has one. kami decides where it applies."""
    for model in _ALL_REGRESSION:
        kami.train(
            _div_regression_signal(),
            target="price",
            model=model,
            explain="silent",
            random_state=7,
        )


def test_the_seed_actually_reaches_the_model():
    """A seed that changes nothing is worse than no seed - it looks like
    control you don't have. A stochastic model must move when it changes."""
    df = _div_regression_signal()
    a = kami.train(
        df,
        target="price",
        model="RandomForestRegressor",
        explain="silent",
        random_state=1,
    )
    b = kami.train(
        df,
        target="price",
        model="RandomForestRegressor",
        explain="silent",
        random_state=999,
    )
    assert a.score != b.score


def test_the_result_records_the_seed_it_used():
    r = kami.train(
        _div_regression_signal(), target="price", explain="silent", random_state=123
    )
    assert r.random_state == 123


# --- the audit -> clean -> train workflow ----------------------------------


def test_look_points_at_audit_and_clean(capsys):
    """The gap that started this: look() reported problems and then offered
    only train(), so a beginner had nowhere to go with what it just told
    them. audit() and clean() existed - look() never mentioned them."""
    kami.look(_messy_df(), target="price")
    out = " ".join(capsys.readouterr().out.split())
    assert "kami.audit(" in out
    assert "kami.clean(" in out


def test_look_without_a_target_still_routes_through_audit_and_clean(capsys):
    """The first thing anyone runs is look(df) with no target. That branch
    used to list 'decide target -> look again -> train' and mention auditing
    only in a tip UNDERNEATH, after training had already been suggested."""
    kami.look(_messy_df())
    out = " ".join(capsys.readouterr().out.split())
    assert "kami.audit(" in out
    assert "kami.clean(" in out
    # Scope the ordering check to the numbered workflow. train() is also
    # mentioned incidentally further up (the missing-values note explains that
    # train fills blanks), and matching the first occurrence anywhere caught
    # that instead of the step list.
    steps = out.split("Next steps", 1)[-1]
    assert steps.index("kami.eda(") < steps.index("kami.audit(")
    assert steps.index("kami.audit(") < steps.index("kami.clean(")
    assert steps.index("kami.clean(") < steps.index("kami.train(")


# --- the workflow spine: eda / engineer / evaluate / explain ---------------


def test_every_step_of_the_roadmap_exists():
    """The roadmap is a promise. Every function it names has to be real."""
    for name in (
        "load",
        "look",
        "eda",
        "audit",
        "clean",
        "engineer",
        "train",
        "evaluate",
        "explain",
        "predict",
        "bakeoff",
        "roadmap",
    ):
        assert hasattr(kami, name), f"roadmap promises kami.{name}()"
        assert callable(getattr(kami, name))


def test_the_whole_roadmap_actually_runs():
    """Walk the documented path end to end. If any step breaks against the
    one before it, this fails - which is the only way to know the guided path
    is a path and not a list of unrelated functions."""
    df = _messy_df()
    kami.eda(df, target="price", charts=False, explain="silent")
    kami.audit(df, target="price")
    kami.clean(df, explain="silent")                    # reports only
    df = kami.clean(df, apply=True, explain="silent")   # ...then fixes
    df = kami.engineer(df, target="price", apply=True, explain="silent")
    kami.suggest_model(df, target="price", explain="silent")
    result = kami.train(df, target="price", explain="silent")
    kami.evaluate(result, charts=False, explain="silent")
    kami.explain(result, charts=False)
    assert isinstance(df, pd.DataFrame)


def test_the_hand_cleaned_roadmap_also_runs():
    """The same path, but cleaning step by step the way clean() teaches it.
    Both routes have to reach a trained model or the teaching is a dead end."""
    df = _messy_df()
    df = kami.fix_column_names(df, explain="silent")
    df = kami.fix_missing_tokens(df, explain="silent")
    df = kami.fix_spaces(df, explain="silent")
    df = kami.fix_case(df, explain="silent")
    df = kami.fix_types(df, explain="silent")
    df = kami.drop_empty(df, explain="silent")
    df = kami.drop_duplicates(df, explain="silent")
    result = kami.train(df, target="price", explain="silent")
    assert result.score is not None


# --- suggest_model: the choice point that used to be missing ----------------


def test_suggest_model_trains_nothing_and_returns_names():
    df = _div_regression_signal()
    picks = kami.suggest_model(df, target="price", explain="silent")
    assert isinstance(picks, list) and len(picks) == 3
    valid = set(kami._MODELS_BY_NAME["regression"])
    for name in picks:
        assert name in valid, f"suggest_model offered '{name}', which train() rejects"


def test_suggest_model_offers_names_train_actually_accepts():
    """Every suggestion must be runnable. This is the failure mode that makes
    a recommendation worse than silence."""
    df = _div_regression_signal()
    for name in kami.suggest_model(df, target="price", explain="silent"):
        result = kami.train(df, target="price", model=name, explain="silent")
        assert result.score is not None


def test_suggest_model_says_what_each_costs_you(capsys):
    kami.suggest_model(_div_regression_signal(), target="price")
    out = " ".join(capsys.readouterr().out.split())
    assert "Costs you:" in out
    assert "not choosing for you" in out


def test_suggest_model_works_for_classification():
    df = pd.DataFrame({"x": list(range(40)),
                       "y": ["a"] * 20 + ["b"] * 20})
    picks = kami.suggest_model(df, target="y", explain="silent")
    valid = set(kami._MODELS_BY_NAME["classification"])
    assert all(p in valid for p in picks)


def test_suggest_model_needs_a_target():
    with pytest.raises(ValueError, match="predicting"):
        kami.suggest_model(_div_regression_signal(), explain="silent")


def test_train_says_out_loud_when_it_picked_for_you(capsys):
    """The original complaint: it suggested a model and trained it anyway, so
    the user never realised a choice existed."""
    kami.train(_div_regression_signal(), target="price")
    out = " ".join(capsys.readouterr().out.split())
    assert "kami chose" in out
    assert "kami.suggest_model(" in out


def test_quickplot_explains_what_the_axes_mean(capsys):
    """A user got a screenful of charts and had no idea what x or y meant."""
    df = pd.DataFrame({"num": list(range(40)),
                       "cat": ["a", "b"] * 20})
    kami.quickplot(df)
    out = " ".join(capsys.readouterr().out.split())
    assert "HOW TO READ THESE" in out
    assert "x-axis" in out and "y-axis" in out
    assert "HOW MANY ROWS" in out


def test_charts_carry_axis_labels():
    """Titles alone are not enough - the axes have to say what they measure."""
    plt = pytest.importorskip("matplotlib.pyplot")
    df = pd.DataFrame({"num": list(range(40)), "cat": ["a", "b"] * 20})

    for call in (lambda: kami.quickplot(df),
                 lambda: kami.hist(df, "num"),
                 lambda: kami.bar(df, x="cat")):
        plt.close("all")
        call()
        for ax in plt.gcf().get_axes():
            if not ax.has_data():
                continue
            assert ax.get_xlabel(), f"a chart axis has no x label: {ax.get_title()}"
            assert ax.get_ylabel(), f"a chart axis has no y label: {ax.get_title()}"
        plt.close("all")


def test_eda_reports_what_moves_with_the_target(capsys):
    kami.eda(_collinear_df(), target="price", charts=False, explain="silent")
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "what moves with 'price'" in out
    assert "correlation, not cause" in out or "sqft" in out


def test_eda_flags_entangled_columns(capsys):
    kami.eda(_collinear_df(), target="price", charts=False, explain="guide")
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "move together" in out


def test_eda_returns_you_to_the_path(capsys):
    kami.eda(_div_regression_signal(), target="price", charts=False, explain="silent")
    out = " ".join(capsys.readouterr().out.split())
    assert "kami.audit(" in out


def test_engineer_suggests_without_changing_anything():
    """Feature engineering is a judgement call. Nothing is created unless the
    user explicitly asks."""
    df = pd.DataFrame(
        {"price": [100.0, 200.0, 300.0, 400.0], "sqft": [10.0, 20.0, 30.0, 40.0]}
    )
    before = df.copy()
    out = kami.engineer(df, target="price", explain="silent")
    pd.testing.assert_frame_equal(df, before)
    pd.testing.assert_frame_equal(out, before)


def test_engineer_builds_a_rate_when_asked():
    # The amount must NOT be the target - see the leakage test below.
    df = pd.DataFrame(
        {
            "rating": [1.0, 2.0, 3.0, 4.0],
            "revenue": [100.0, 200.0, 300.0, 400.0],
            "sqft": [10.0, 20.0, 30.0, 40.0],
        }
    )
    out = kami.engineer(df, target="rating", apply=True, explain="silent")
    assert "revenue_per_sqft" in out.columns
    assert out["revenue_per_sqft"].iloc[0] == 10.0


def test_engineer_never_divides_by_zero():
    df = pd.DataFrame(
        {"rating": [1.0, 2.0], "revenue": [100.0, 200.0], "sqft": [0.0, 20.0]}
    )
    out = kami.engineer(df, target="rating", apply=True, explain="silent")
    assert pd.isna(out["revenue_per_sqft"].iloc[0])


def test_engineer_warns_about_leakage(capsys):
    df = pd.DataFrame({"price": [100.0, 200.0], "sqft": [10.0, 20.0]})
    kami.engineer(df, target="price", explain="guide")
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "leakage" in out
    assert "after the answer" in out


def test_engineer_refuses_to_build_a_rate_out_of_the_target():
    """price_per_sqft when price IS the target is leakage, not a feature."""
    df = pd.DataFrame(
        {"price": [100.0, 200.0, 300.0, 400.0], "sqft": [10.0, 20.0, 30.0, 40.0]}
    )
    out = kami.engineer(df, target="price", apply=True, explain="silent")
    assert "price_per_sqft" not in out.columns


def test_engineer_builds_only_what_you_picked():
    df = pd.DataFrame({"rating": [1.0, 2.0, 3.0, 4.0],
                       "revenue": [100.0, 200.0, 300.0, 400.0],
                       "sqft": [10.0, 20.0, 30.0, 40.0],
                       "signed": pd.to_datetime(
                           ["2024-01-01", "2024-02-05", "2024-03-09", "2024-04-11"])})
    everything = kami.engineer(df, target="rating", apply=True, explain="silent")
    just_one = kami.engineer(df, target="rating", build=[1], explain="silent")
    assert len(just_one.columns) < len(everything.columns)
    assert len(just_one.columns) > len(df.columns)


def test_engineer_build_accepts_a_bare_number():
    df = pd.DataFrame({"rating": [1.0, 2.0], "revenue": [100.0, 200.0],
                       "sqft": [10.0, 20.0]})
    out = kami.engineer(df, target="rating", build=1, explain="silent")
    assert "revenue_per_sqft" in out.columns


def test_engineer_refuses_an_idea_marked_yours_to_make(capsys):
    """Idea 2 here is 'Totals and differences' - flagged 'yours to make'
    because it needs a judgement about the subject. Asking to build it must
    explain that, not silently do nothing."""
    df = pd.DataFrame({"rating": [1.0, 2.0], "revenue": [100.0, 200.0],
                       "sqft": [10.0, 20.0]})
    kami.engineer(df, target="rating", explain="silent")
    printed = capsys.readouterr().out
    unbuildable = [int(line.strip().split(".")[0])
                   for line in printed.splitlines()
                   if "yours to make" in line]
    assert unbuildable, "expected at least one 'yours to make' idea"
    with pytest.raises(ValueError, match="yours to make"):
        kami.engineer(df, target="rating", build=unbuildable[:1], explain="silent")


def test_engineer_refuses_a_number_that_does_not_exist():
    df = pd.DataFrame({"rating": [1.0, 2.0], "revenue": [100.0, 200.0],
                       "sqft": [10.0, 20.0]})
    with pytest.raises(ValueError, match="Can't build idea number"):
        kami.engineer(df, target="rating", build=[99], explain="silent")


def test_engineer_lists_the_numbers_you_can_pick(capsys):
    df = pd.DataFrame({"rating": [1.0, 2.0], "revenue": [100.0, 200.0],
                       "sqft": [10.0, 20.0]})
    kami.engineer(df, target="rating")
    out = " ".join(capsys.readouterr().out.split())
    assert "build=" in out
    assert "do not have to take them all" in out


def test_engineer_says_why_it_wont_build_the_obvious_rate(capsys):
    """Silently offering nothing teaches nothing. It has to name the reason."""
    df = pd.DataFrame({"price": [100.0, 200.0], "sqft": [10.0, 20.0]})
    kami.engineer(df, target="price", explain="guide")
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "do not build this" in out
    assert "hands the model the answer" in out


def test_evaluate_puts_the_score_next_to_doing_nothing(capsys):
    result = kami.train(_div_regression_signal(), target="price", explain="silent")
    kami.evaluate(result, charts=False, explain="guide")
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "always guessing the average" in out
    assert "mae" in out


def test_evaluate_calls_out_a_model_that_only_matches_the_baseline(capsys):
    """95% accuracy on a 95/5 split is not a good model."""
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "y": ["no"] * (n - 20) + ["yes"] * 20,
        }
    )
    result = kami.train(df, target="y", explain="silent")
    kami.evaluate(result, charts=False, explain="silent")
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "learned little" in out or "careful" in out


def test_explain_passes_a_refusal_straight_through(capsys):
    """feature_importance refuses plain LinearRegression on purpose. explain()
    must surface that reasoning, not swallow it into a blank section."""
    result = kami.train(
        _div_regression_signal(),
        target="price",
        model="LinearRegression",
        explain="silent",
    )
    kami.explain(result, charts=False)
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "original units" in out


def test_explain_separates_importance_from_effect(capsys):
    """The commonest misreading: treating 'the model used this column' as
    'changing this column would change the answer'."""
    result = kami.train(_div_regression_signal(), target="price", explain="silent")
    kami.explain(result, charts=False)
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "does not say what would happen if you changed one" in out
    assert "kami.whatif(" in out


def test_roadmap_names_all_eight_workflow_questions(capsys):
    kami.roadmap()
    out = " ".join(capsys.readouterr().out.split())
    for call in (
        "kami.look(",
        "kami.eda(",
        "kami.audit(",
        "kami.clean(",
        "kami.engineer(",
        "kami.suggest_model(",
        "kami.train(",
        "kami.evaluate(",
        "kami.explain(",
    ):
        assert call in out, f"roadmap is missing {call}"


def test_roadmap_names_every_cleaning_step(capsys):
    """The cleaning toolkit is only useful if it's discoverable."""
    kami.roadmap()
    out = " ".join(capsys.readouterr().out.split())
    for call in ("kami.fix_column_names(", "kami.fix_missing_tokens(",
                 "kami.fix_spaces(", "kami.fix_case(", "kami.fix_types(",
                 "kami.drop_empty(", "kami.drop_duplicates(",
                 "kami.check_outliers("):
        assert call in out, f"roadmap never mentions {call}"


def test_every_function_the_roadmap_names_exists(capsys):
    """A roadmap that names a function nobody wrote is a dead end. This walks
    the printed text and checks every kami.<name>( against the module."""
    kami.roadmap()
    out = capsys.readouterr().out
    for name in set(re.findall(r"kami\.([a-z_]+)\(", out)):
        assert hasattr(kami, name), f"roadmap names kami.{name}(), which doesn't exist"
        assert callable(getattr(kami, name))


def test_roadmap_keeps_the_steps_in_order(capsys):
    kami.roadmap()
    out = " ".join(capsys.readouterr().out.split())
    order = [
        "kami.look(",
        "kami.eda(",
        "kami.audit(",
        "kami.clean(",
        "kami.engineer(",
        "kami.train(",
        "kami.evaluate(",
        "kami.explain(",
        "kami.predict(",
    ]
    positions = [out.index(c) for c in order]
    assert positions == sorted(positions), "roadmap steps are out of order"


def test_roadmap_checks_before_it_cleans(capsys):
    """roadmap() used to list CLEAN (optional) at step 2, before EXPLORE and
    CHECK. You cannot sensibly fix problems you have not looked for, and a
    step labelled optional is a step nobody takes."""
    kami.roadmap()
    out = " ".join(capsys.readouterr().out.split())
    assert out.index("kami.audit(") < out.index("kami.clean(")
    assert "CLEAN  (optional)" not in out


def test_roadmap_and_look_teach_the_same_order(capsys):
    """Two different workflows in one library is worse than either alone."""
    kami.roadmap()
    road = " ".join(capsys.readouterr().out.split())
    kami.look(_messy_df())
    steps = " ".join(capsys.readouterr().out.split()).split("Next steps", 1)[-1]
    for text in (road, steps):
        assert text.index("kami.audit(") < text.index("kami.clean(")
        assert text.index("kami.clean(") < text.index("kami.train(")


def test_look_never_suggests_a_call_that_would_error(capsys):
    """clean() takes no target argument. A suggested line that raises
    TypeError when copied is worse than no suggestion at all."""
    kami.look(_messy_df(), target="price")
    out = capsys.readouterr().out
    assert "kami.clean(df, target=" not in out
    kami.look(_messy_df())
    out = capsys.readouterr().out
    assert "kami.clean(df, target=" not in out


def test_the_suggested_workflow_actually_runs():
    """Every command look() prints should work when pasted. Cheapest possible
    guard against suggesting an API that has drifted."""
    df = _messy_df()
    kami.audit(df, target="price")
    cleaned = kami.clean(df, apply=True)
    assert isinstance(cleaned, pd.DataFrame)
    kami.train(cleaned, target="price", explain="silent")


def _duplicated_df(n=200, copies=60, seed=0):
    """A clean table with rows deliberately repeated - the classic reason a
    cross-validated score comes out too good."""
    rng = np.random.default_rng(seed)
    base = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
        }
    )
    base["price"] = 3 * base["a"] - 2 * base["b"] + rng.normal(0, 0.3, n)
    return pd.concat([base, base.head(copies)], ignore_index=True)


def test_duplicate_rows_are_counted_and_announced(capsys):
    kami.train(_duplicated_df(), target="price", explain="guide")
    out = " ".join(capsys.readouterr().out.split())
    assert "exact copies" in out
    assert "60" in out  # the count, quoted back
    assert "drop_duplicates" in out


def test_the_duplicate_warning_says_the_score_is_too_generous(capsys):
    """A count on its own doesn't tell anyone why it matters."""
    kami.train(_duplicated_df(), target="price", explain="guide")
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "too generous" in out
    assert "memorised" in out or "memorized" in out


def test_duplicates_are_reported_not_silently_deleted():
    """Repeats are sometimes real. Deleting somebody's rows without asking is
    worse than reporting a caveated number."""
    df = _duplicated_df()
    result = kami.train(df, target="price", explain="silent")
    assert result.n_rows == len(df)


def test_clean_data_gets_no_duplicate_warning(capsys):
    kami.train(_div_regression_signal(), target="price", explain="guide")
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "exact copies" not in out


def test_contradictory_rows_are_called_out_separately(capsys):
    """Same features, different answer - a ceiling on any score, and a
    different problem from a plain copy."""
    df = pd.DataFrame(
        {
            "a": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0] * 8,
            "b": [5.0, 5.0, 6.0, 6.0, 7.0, 7.0] * 8,
            "price": [10.0, 99.0, 20.0, 88.0, 30.0, 77.0] * 8,
        }
    )
    kami.train(df, target="price", explain="guide")
    out = " ".join(capsys.readouterr().out.split())
    assert "identical columns but a DIFFERENT" in out


# --- regression baseline ---------------------------------------------------


def test_regression_scorecard_shows_a_baseline(capsys):
    """Classification was always told what guessing looks like. Regression
    got an R2 with nothing to judge it against."""
    kami.train(_div_regression_signal(), target="price", explain="guide")
    out = " ".join(capsys.readouterr().out.split())
    assert "Baseline RMSE" in out
    assert "always guess the average" in out


def test_the_baseline_is_compared_in_plain_english(capsys):
    kami.train(_div_regression_signal(), target="price", explain="guide")
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "closer" in out


def test_a_useless_model_is_told_it_is_no_better_than_guessing(capsys):
    """Pure noise: R2 near zero. The scorecard has to say so in words, not
    just print a small number and a verdict."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "a": rng.normal(size=300),
            "b": rng.normal(size=300),
            "price": rng.normal(size=300),  # unrelated to everything
        }
    )
    kami.train(df, target="price", explain="guide")
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "no better than guessing" in out


def test_the_baseline_explains_what_r2_actually_measures(capsys):
    kami.train(_div_regression_signal(), target="price", explain="teacher")
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "r2 = 0" in out
    assert "negative r2" in out


def _collinear_df(n=300, seed=0):
    """Three columns telling the same story, like sqft / bedrooms / bathrooms
    in a housing table. The model predicts well and cannot say which one
    deserves the credit."""
    rng = np.random.default_rng(seed)
    sqft = rng.normal(2000, 500, n)
    return pd.DataFrame(
        {
            "sqft": sqft,
            "bedrooms": sqft / 500 + rng.normal(0, 0.15, n),  # r ~ 0.95
            "bathrooms": sqft / 800 + rng.normal(0, 0.20, n),  # r ~ 0.90
            "age": rng.integers(0, 60, n),  # independent
            "price": sqft * 300 + rng.normal(0, 20000, n),
        }
    )


def test_correlated_columns_are_detected():
    pairs = kami._find_correlated_pairs(_collinear_df().drop(columns=["price"]))
    found = {frozenset((a, b)) for a, b, _ in pairs}
    assert frozenset(("sqft", "bedrooms")) in found
    assert all(r >= 0.8 for _, _, r in pairs)


def test_independent_columns_are_not_flagged():
    """A false alarm here would train people to ignore the warning."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: rng.normal(size=200) for c in "abcd"})
    assert kami._find_correlated_pairs(df) == []


def test_correlated_pairs_are_sorted_strongest_first():
    pairs = kami._find_correlated_pairs(_collinear_df().drop(columns=["price"]))
    assert pairs == sorted(pairs, key=lambda t: -t[2])


def test_train_warns_about_entangled_columns(capsys):
    kami.train(_collinear_df(), target="price", explain="guide")
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "move together" in out


def test_the_result_carries_the_correlated_pairs():
    result = kami.train(_collinear_df(), target="price", explain="silent")
    assert result.correlated_pairs
    assert all(len(p) == 3 for p in result.correlated_pairs)


def test_feature_importance_says_the_ranking_is_unstable(capsys):
    """The actual complaint this fixes.

    Someone who knows square footage drives price sees it share the top with
    bedrooms and bathrooms and concludes the ranking is broken. It isn't - the
    three columns tell the model the same story and it has no way to attribute
    the credit. Kami has to say that, or the reader draws the wrong conclusion.
    """
    result = kami.train(_collinear_df(), target="price", explain="silent")
    kami.feature_importance(result, chart=False)
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "careful" in out
    assert "move together" in out
    assert "one group that matters" in out


def test_the_tree_warning_says_suppressed_not_merely_reordered(capsys):
    """Measured on real data: dropping sqft cost only 0.16 R2 and bedrooms
    went from 0% to 85%. That is not a ranking 'flipping order' - the runner-up
    was being zeroed out. The warning has to describe what actually happens."""
    result = kami.train(_collinear_df(), target="price", explain="silent")
    kami.feature_importance(result, chart=False)
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "picks one column at every split" in out
    assert "not necessarily useless" in out


def test_the_warning_hands_you_the_test_that_settles_it(capsys):
    """A caution with no way to check it is just anxiety. Dropping the column
    and retraining is the one experiment that answers the question."""
    result = kami.train(_collinear_df(), target="price", explain="silent")
    kami.feature_importance(result, chart=False)
    out = " ".join(capsys.readouterr().out.split())
    assert "df.drop(columns=" in out
    assert "barely moves" in out.lower()


def test_the_warning_says_permutation_importance_would_not_help_either(capsys):
    """Otherwise the obvious next question - 'so use a better measure?' - gets
    the wrong answer. Nothing separates entangled columns."""
    result = kami.train(_collinear_df(), target="price", explain="silent")
    kami.feature_importance(result, chart=False)
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "permutation" in out


def test_no_instability_warning_when_columns_are_independent(capsys):
    result = kami.train(_div_regression_signal(), target="price", explain="silent")
    kami.feature_importance(result, chart=False)
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "unstable" not in out


def test_tree_importance_warns_about_its_cardinality_bias(capsys):
    """Gini importance quietly favours columns with many distinct values, so
    an ID column can outrank a real driver. A reader who isn't told that will
    trust the wrong row."""
    result = kami.train(_div_regression_signal(), target="price", explain="silent")
    kami.feature_importance(result, chart=False)
    # Flatten first: _wrap() breaks lines at ~78 chars and will happily split a
    # phrase down the middle, so a raw substring match fails on wording that is
    # actually present. Same trick the bakeoff tests use.
    out = " ".join(capsys.readouterr().out.split()).lower()
    assert "many distinct values" in out


# --- what-if sensitivity analysis (kami.whatif) -----------------------------


def test_whatif_numeric_sweep_returns_rows(capsys):
    result = kami.train(_div_regression_signal(), target="price", explain="silent")
    rows = kami.whatif(result, {"a": 1.0, "b": 50.0}, feature="b", values=[10, 50, 100])
    out = capsys.readouterr().out
    assert "WHAT-IF" in out
    assert len(rows) == 3


def test_whatif_auto_values_for_categorical():
    result = kami.train(_div_mixed_classification(), target="churn", explain="silent")
    rows = kami.whatif(
        result,
        {"age": 50, "region": "North", "premium": True},
        feature="region",
        show=False,
    )
    # should sweep across the categories seen in training
    assert len(rows) >= 2


def test_whatif_rejects_unknown_feature():
    result = kami.train(_div_regression_signal(), target="price", explain="silent")
    with pytest.raises(ValueError, match="trained on"):
        kami.whatif(result, {"a": 1.0}, feature="nope")


# --- Phase 5 guardrails + quickplot -----------------------------------------


def _dated_regression_df(n=200, seed=4):
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime("2020-01-01") + pd.to_timedelta(
        rng.integers(0, 1200, n), unit="D"
    )
    sqft = rng.uniform(800, 3000, n)
    price = sqft * 200 + dates.month * 2500 + rng.normal(0, 8000, n)
    return pd.DataFrame(
        {"sale_date": dates, "sqft": sqft.round(0), "price": price.round(0)}
    )


def test_date_columns_are_engineered_into_numeric_features():
    result = kami.train(_dated_regression_df(), target="price", explain="silent")
    assert "sale_date" in result.input_columns  # template still shows the raw date
    assert "sale_date" not in result.feature_columns  # but the model uses the parts
    for part in (
        "sale_date_year",
        "sale_date_month",
        "sale_date_day",
        "sale_date_dayofweek",
    ):
        assert part in result.feature_columns
    assert result._date_cols == ["sale_date"]


def test_predict_accepts_a_date_string_after_training():
    result = kami.train(_dated_regression_df(), target="price", explain="silent")
    preds = result.predict({"sale_date": "2021-07-15", "sqft": 2000}, show=False)
    assert len(preds) == 1


def test_find_id_like_catches_email_and_username():
    df = pd.DataFrame(
        {
            "email": [f"u{i}@x.com" for i in range(10)],
            "username": [f"name{i}" for i in range(10)],
            "age": [25, 30, 25, 40, 30, 25, 50, 40, 30, 25],  # repeats -> not id-like
        }
    )
    suspects = kami._find_id_like(df)
    assert "email" in suspects and "username" in suspects
    assert "age" not in suspects


def test_audit_flags_name_based_leakage(capsys):
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"sqft": rng.uniform(800, 3000, 80)})
    df["price"] = df["sqft"] * 200
    df["sale_price"] = rng.normal(100, 5, 80)  # name looks derived from 'price'
    kami.audit(df, target="price")
    assert "name looks derived" in capsys.readouterr().out


def test_tiny_test_set_warns(capsys):
    rng = np.random.default_rng(3)
    small = pd.DataFrame({"a": rng.normal(0, 1, 60), "price": rng.normal(0, 1, 60)})
    kami.train(small, target="price", explain="guide")
    out = capsys.readouterr().out
    assert "test set" in out and "HEADS UP" in out


def test_quickplot_runs_without_error():
    rng = np.random.default_rng(2)
    df = pd.DataFrame(
        {"age": rng.integers(18, 80, 100), "region": rng.choice(["N", "S", "E"], 100)}
    )
    kami.quickplot(df)  # Agg backend (set at top of file); just shouldn't raise


def test_quickplot_needs_plottable_columns():
    df = pd.DataFrame({"d": pd.to_datetime(["2020-01-01", "2020-01-02"])})
    with pytest.raises(ValueError, match="Nothing to plot"):
        kami.quickplot(df)


# --- conclusion-first interpretation + confidence ---------------------------


def test_train_prints_conclusion_block(capsys):
    kami.train(_div_regression_signal(), target="price", explain="guide")
    out = capsys.readouterr().out
    assert "WHAT KAMI FOUND" in out
    assert "Question" in out and "Answer" in out
    assert "What we learned" in out
    assert "Confidence" in out


def test_conclusion_uses_plain_english_score(capsys):
    kami.train(_div_regression_signal(), target="price", explain="guide")
    out = capsys.readouterr().out
    assert "explains about" in out  # plain-English R2
    assert "[" in out and "]" in out  # the star verdict


def test_done_wording_is_encouraging(capsys):
    kami.train(_div_regression_signal(), target="price", explain="guide")
    out = capsys.readouterr().out
    assert "ready to use" in out
    assert "Done!" not in out  # old wording is gone


def test_confidence_is_stored_and_rated():
    big = kami.train(_div_regression_signal(), target="price", explain="silent")
    assert big.confidence in ("High", "Moderate", "Low")
    tiny = kami.train(
        _div_regression_signal().head(25), target="price", explain="silent"
    )
    assert tiny.confidence == "Low"  # very little data -> low confidence


def test_confidence_appears_in_summary(capsys):
    result = kami.train(_div_regression_signal(), target="price", explain="silent")
    result.summary()
    assert "Confidence" in capsys.readouterr().out


def test_no_signal_conclusion_does_not_name_drivers(capsys):
    kami.train(_div_no_signal(), target="y", explain="guide")
    out = capsys.readouterr().out
    assert "do no better than guessing" in out.lower() or "don't explain" in out.lower()
    assert (
        "look most related" not in out
    )  # no misleading "top drivers" when there's no signal


def test_silent_training_prints_nothing_even_with_conclusion(capsys):
    kami.train(_div_regression_signal(), target="price", explain="silent")
    assert capsys.readouterr().out == ""


# --- Kami Academy lessons + translate ---------------------------------------


def test_learn_lesson_is_story_first(capsys):
    kami.learn("RandomForest")
    out = capsys.readouterr().out
    assert "KAMI ACADEMY" in out
    assert "Difficulty" in out
    assert "GOOD FIT WHEN" in out
    assert "kami.train(" in out  # the "try it" snippet


def test_translate_menu_lists_terms(capsys):
    kami.translate()
    out = capsys.readouterr().out
    assert "Overfitting" in out
    assert "kami.translate(" in out


def test_translate_known_term(capsys):
    kami.translate("overfitting")
    out = capsys.readouterr().out
    assert "memorised" in out or "memorized" in out
    assert "Why it matters" in out


def test_translate_accepts_aliases(capsys):
    kami.translate("R2")
    assert "R-squared" in capsys.readouterr().out
    kami.translate("data leakage")
    assert "leakage" in capsys.readouterr().out.lower()


def test_translate_unknown_term_errors():
    with pytest.raises(ValueError, match="don't have a translation"):
        kami.translate("flux capacitor")


# --- narrative charts + fold bars + suggest_charts --------------------------


def test_scatter_prints_narration(capsys):
    df = _div_regression_signal()
    kami.scatter(df, x="a", y="price")
    out = capsys.readouterr().out
    assert "What you're looking at" in out
    assert "relationship" in out


def test_chart_notes_can_be_silenced(capsys):
    df = _div_regression_signal()
    kami.scatter(df, x="a", y="price", notes=False)
    assert "What you're looking at" not in capsys.readouterr().out


def test_plot_predictions_narration(capsys):
    result = kami.train(_div_regression_signal(), target="price", explain="silent")
    kami.plot_predictions(result)
    out = capsys.readouterr().out
    assert "What you're looking at" in out
    assert "perfect prediction" in out or "dashed line" in out


def test_cross_validation_shows_fold_bars(capsys):
    kami.train(
        _div_regression_signal(), target="price", validate="cross", explain="guide"
    )
    out = capsys.readouterr().out
    assert "SCORE ON EACH FOLD" in out
    assert "Fold 1  |" in out  # the ASCII bar
    assert "#" in out


def test_suggest_charts_recommends_by_column_type(capsys):
    df = _div_mixed_classification()  # has numeric + a text column
    kami.suggest_charts(df)
    out = capsys.readouterr().out
    assert "Chart ideas" in out
    assert "kami.hist(df" in out
    assert "kami.quickplot(df)" in out


def test_suggest_charts_needs_chartable_columns():
    df = pd.DataFrame({"d": pd.to_datetime(["2020-01-01", "2020-01-02"])})
    df = df.drop(columns=["d"])  # empty frame -> nothing to chart
    with pytest.raises(ValueError, match="couldn't find"):
        kami.suggest_charts(df)


# --- Pass 5: structure, navigation, convenience -----------------------------


def test_train_ignore_drops_columns(capsys):
    df = _div_regression_signal().copy()
    df["junk"] = range(len(df))
    result = kami.train(df, target="price", ignore=["junk"], explain="silent")
    assert "junk" not in result.feature_columns


def test_train_ignore_warns_on_unknown_column(capsys):
    df = _div_regression_signal()
    kami.train(df, target="price", ignore=["not_a_column"], explain="guide")
    out = capsys.readouterr().out
    assert "Couldn't ignore" in out


def test_look_reuses_last_dataframe(capsys):
    df = _div_regression_signal()
    kami.look(df)  # remembers df
    capsys.readouterr()
    kami.look(target="price")  # no df passed -> should reuse
    out = capsys.readouterr().out
    assert "Kami is looking at your data" in out


def test_look_without_any_dataframe_is_friendly():
    kami._LAST_DF = None  # nothing remembered
    with pytest.raises(ValueError, match="don't have one remembered"):
        kami.look(target="price")


def test_explicit_none_still_hits_overwrite_trap():
    kami.look(_div_regression_signal())  # set a remembered df
    with pytest.raises(ValueError, match="empty"):
        kami.train(None, target="price")  # explicit None != omitted


def test_models_lists_recommended(capsys):
    kami.models("regression")
    out = capsys.readouterr().out
    assert "RandomForestRegressor" in out
    assert "[recommended]" in out
    assert "LogisticRegression" not in out  # filtered to regression only


def test_models_rejects_bad_task():
    with pytest.raises(ValueError, match="regression"):
        kami.models("banana")


def test_roadmap_shows_ordered_journey(capsys):
    kami.roadmap()
    out = capsys.readouterr().out
    assert "ROADMAP" in out
    assert "1. LOAD" in out
    assert "kami.train(" in out


def test_look_points_to_models_instead_of_dumping_list(capsys):
    kami.look(_div_regression_signal(), target="price")
    out = capsys.readouterr().out
    assert "kami.models(" in out  # pointer present
    assert "Recommended model:" in out


def test_bakeoff_passes_ignore_through(capsys):
    df = _div_regression_signal().copy()
    df["junk"] = range(len(df))
    champ = kami.bakeoff(df, target="price", ignore=["junk"], explain="silent")
    assert "junk" not in champ.feature_columns


# --- numeric-text handling (currency/commas) + recommend stems --------------


def _money_frame():
    rng = np.random.default_rng(5)
    n = 120
    size = rng.integers(800, 4000, n)
    price = size * 50 + rng.normal(0, 5000, n)
    return pd.DataFrame(
        {
            "sqft": size,
            "mileage": ["{:,}".format(int(v)) for v in size * 7],  # commas
            "price_usd": [
                "${:,}".format(int(p)) for p in price.clip(1000)
            ],  # $ + commas
        }
    )


def test_clean_converts_currency_and_comma_numbers(capsys):
    df = kami.clean(_money_frame(), apply=True)
    assert pd.api.types.is_numeric_dtype(df["mileage"])
    assert pd.api.types.is_numeric_dtype(df["price_usd"])


def test_fix_types_converts_currency_and_comma_numbers():
    """Same guarantee via the single-step function, since that's now the
    route clean() actually recommends."""
    df = kami.fix_types(_money_frame(), explain="silent")
    assert pd.api.types.is_numeric_dtype(df["mileage"])
    assert pd.api.types.is_numeric_dtype(df["price_usd"])


def test_clean_keeps_european_decimal_comma():
    df = pd.DataFrame({"weight": ["49,99", "12,50", "8,00", "100,25"]})
    out = kami.clean(df, apply=True)
    assert pd.api.types.is_numeric_dtype(out["weight"])
    assert abs(float(out["weight"].iloc[0]) - 49.99) < 1e-6  # not 4999


def test_fix_types_keeps_european_decimal_comma():
    df = pd.DataFrame({"weight": ["49,99", "12,50", "8,00", "100,25"]})
    out = kami.fix_types(df, explain="silent")
    assert abs(float(out["weight"].iloc[0]) - 49.99) < 1e-6


def test_detect_task_sees_numeric_text_as_regression():
    y = pd.Series(["${:,}".format(v) for v in range(1000, 1000 + 60 * 100, 100)])
    assert kami._detect_task(y, None) == "regression"


def test_look_flags_numeric_text_target(capsys):
    kami.look(_money_frame(), target="price_usd")
    out = capsys.readouterr().out
    assert "REGRESSION" in out
    assert "numbers stored as text" in out


def test_train_coerces_numeric_text_target(capsys):
    result = kami.train(_money_frame(), target="price_usd", explain="guide")
    out = capsys.readouterr().out
    assert result.task == "regression"
    assert "stored as text" in out
    assert result.score is not None


def test_recommend_surfaces_priced_target(capsys):
    kami.recommend(_money_frame())
    out = capsys.readouterr().out
    # price_usd is a numeric-looking text column; it should rank above raw sqft
    assert out.index("price_usd") < out.index("sqft")


# --- QA-round fixes: model-family override, currency codes, near-constant, wrapping ---


def _count_target_frame():
    rng = np.random.default_rng(9)
    n = 150
    x = rng.uniform(0, 100, n)
    days = (1 + x * 0.08 + rng.normal(0, 0.5, n)).round().clip(1).astype(int)
    return pd.DataFrame({"feat_a": x, "feat_b": rng.normal(0, 1, n), "days": days})


def test_regressor_model_overrides_classification_guess():
    df = _count_target_frame()
    assert kami._detect_task(df["days"], None) == "classification"  # few distinct ints
    result = kami.train(
        df, target="days", model="GradientBoostingRegressor", explain="silent"
    )
    assert result.task == "regression"  # model family wins, no crash


def test_classifier_model_overrides_regression_guess():
    rng = np.random.default_rng(4)
    n = 240
    code = rng.integers(0, 20, n)  # 20 distinct int codes
    df = pd.DataFrame({"feat": rng.normal(0, 1, n), "code": code})
    assert kami._detect_task(df["code"], None) == "regression"  # >15 distinct ints
    result = kami.train(df, target="code", model="LogisticRegression", explain="silent")
    assert result.task == "classification"  # classifier family wins


def test_clean_strips_currency_codes():
    df = pd.DataFrame({"price": ["316,16 EUR", "108,42 EUR", "1,000 USD", "50 GBP"]})
    out = kami.clean(df, apply=True)
    assert pd.api.types.is_numeric_dtype(out["price"])
    assert abs(float(out["price"].iloc[0]) - 316.16) < 1e-6  # european decimal comma
    assert abs(float(out["price"].iloc[2]) - 1000.0) < 1e-6  # thousands comma + code


def test_audit_flags_near_constant_column(capsys):
    n = 200
    status = ["OK"] * 194 + ["FAULT"] * 6  # exactly 97% one value
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {"x": rng.normal(0, 1, n), "status": status, "y": rng.normal(0, 1, n)}
    )
    kami.audit(df, target="y")
    out = capsys.readouterr().out
    assert "status: one value covers" in out


def test_busy_train_output_stays_within_width(capsys):
    rng = np.random.default_rng(11)
    n = 200
    df = pd.DataFrame(
        {
            "many": ["cat_" + str(i % 80) for i in range(n)],  # high-card -> warning
            "noise": rng.normal(0, 1, n),
            "a": rng.normal(0, 1, n),
            "price": rng.normal(50, 5, n) + rng.uniform(0, 10, n),
        }
    )
    kami.train(df, target="price", ignore=["noise"], explain="teacher")
    out = capsys.readouterr().out
    code = ("kami.", "new_row", "result =", "champ =", "predictions =", "= kami")
    long_lines = [
        l for l in out.splitlines() if len(l) > 100 and not any(m in l for m in code)
    ]
    assert long_lines == [], long_lines


# --- next round: scaling for distance models + high-cardinality grouping -----


def test_distance_model_is_scaled_but_named_correctly():
    from sklearn.pipeline import Pipeline

    rng = np.random.default_rng(7)
    n = 200
    big, small = rng.uniform(0, 10000, n), rng.uniform(0, 1, n)
    df = pd.DataFrame(
        {"big": big, "small": small, "label": ((big / 10000 + small) > 1.0).astype(int)}
    )
    r = kami.train(df, target="label", model="KNeighborsClassifier", explain="silent")
    assert isinstance(r.raw, Pipeline)  # scaling applied
    assert r.model_name == "KNeighborsClassifier"  # but named correctly
    assert r.predict({"big": 5000, "small": 0.5}, show=False) is not None


def test_tree_model_is_not_scaled():
    from sklearn.pipeline import Pipeline

    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "a": rng.normal(0, 1, 80),
            "b": rng.normal(0, 1, 80),
            "y": rng.integers(0, 2, 80),
        }
    )
    r = kami.train(df, target="y", model="RandomForestClassifier", explain="silent")
    assert not isinstance(r.raw, Pipeline)
    assert r.model_name == "RandomForestClassifier"


def test_scaling_note_shown_for_distance_model(capsys):
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "a": rng.uniform(0, 1000, 120),
            "b": rng.uniform(0, 1, 120),
            "y": rng.integers(0, 2, 120),
        }
    )
    kami.train(df, target="y", model="SVC", explain="guide")
    assert "Scaling your number columns" in capsys.readouterr().out


def _high_card_frame(n=300, distinct=120):
    rng = np.random.default_rng(13)
    cat = ["item_" + str(i % distinct) for i in range(n)]
    x = rng.normal(0, 1, n)
    return pd.DataFrame({"cat": cat, "x": x, "price": x * 5 + rng.normal(0, 1, n)})


def test_high_cardinality_grouped_to_other(capsys):
    r = kami.train(_high_card_frame(), target="price", explain="guide")
    flat = " ".join(capsys.readouterr().out.split())  # ignore line wrapping
    assert "grouped the rest as 'Other'" in flat
    assert "cat_Other" in r.feature_columns
    cat_cols = [c for c in r.feature_columns if c.startswith("cat_")]
    assert len(cat_cols) <= 31  # 120 cats must not -> 120 columns


def test_predict_unseen_category_maps_to_other():
    r = kami.train(_high_card_frame(), target="price", explain="silent")
    pred = r.predict({"cat": "totally_new_category", "x": 0.5}, show=False)
    assert pred is not None and len(pred) == 1


def test_low_cardinality_not_grouped(capsys):
    rng = np.random.default_rng(2)
    n = 200
    df = pd.DataFrame(
        {
            "color": rng.choice(["red", "blue", "green"], n),
            "x": rng.normal(0, 1, n),
            "price": rng.normal(50, 5, n),
        }
    )
    r = kami.train(df, target="price", explain="guide")
    out = capsys.readouterr().out
    assert "grouped the rest" not in out  # only 3 categories
    assert "color_Other" not in r.feature_columns


# --- chaos/robustness: messy dates, inf, null targets, large columns ---------


def test_safe_to_datetime_survives_mixed_timezones():
    # this exact input makes pd.to_datetime RAISE even with errors='coerce'
    s = pd.Series(["2022-01-01 00:00+01:00", "2022-06-01 00:00+02:00", "junk", ""])
    out = kami._safe_to_datetime(s)  # must not raise
    assert len(out) == len(s)
    assert pd.api.types.is_datetime64_any_dtype(out)


def test_clean_survives_timezone_trap_column():
    n = 60
    df = pd.DataFrame(
        {
            "ts": ["2022-01-01 00:00+01:00", "2022-06-01 00:00+02:00"] * (n // 2),
            "x": list(range(n)),
            "price": [float(i) for i in range(n)],
        }
    )
    out = kami.clean(df, apply=True)  # previously crashed with ValueError
    assert isinstance(out, pd.DataFrame)
    assert len(out) <= n
    kami.fix_types(df, explain="silent")  # the single-step route too


def test_train_survives_inf_features_and_null_target():
    rng = np.random.default_rng(1)
    n = 200
    x = rng.normal(0, 1, n)
    feat = x * 3 + rng.normal(0, 0.5, n)
    feat[rng.choice(n, 5, replace=False)] = np.inf  # inf in a feature column
    df = pd.DataFrame({"feat": feat, "x": x, "target": x * 10 + rng.normal(0, 1, n)})
    df.loc[rng.choice(n, 10, replace=False), "target"] = np.nan  # null target rows
    r = kami.train(df, target="target", explain="silent")  # must not crash
    assert r.task == "regression" and r.score is not None


def test_train_errors_clearly_when_target_all_blank():
    df = pd.DataFrame({"a": [1, 2, 3, 4], "y": [np.nan, np.nan, np.nan, np.nan]})
    with pytest.raises(ValueError, match="nothing to learn|blank"):
        kami.train(df, target="y", explain="silent")


def test_numeric_text_fraction_handles_large_column():
    big = pd.Series(["${:,}".format(i) for i in range(20000)] + ["junk"] * 1000)
    frac = kami._numeric_text_fraction(big)  # samples internally, stays fast
    assert 0.9 < frac <= 1.0


def test_look_output_stays_within_width():
    rng = np.random.default_rng(7)
    n = 200
    df = pd.DataFrame(
        {
            "some_really_long_column_name_here": [
                "verylongvalue_" + str(i) for i in range(n)
            ],
            "many_cats": ["category_label_number_" + str(i % 60) for i in range(n)],
            "uuid_like": [f"{i:08x}-{i:04x}-abcdef0" for i in range(n)],
            "x": rng.normal(0, 1, n),
            "price": rng.normal(50, 5, n),
        }
    )
    import io
    import contextlib

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        kami.look(df, target="price")
    # check only the column-profile + advice section (the dataframe head preview is
    # rendered by pandas and is inherently wide; it isn't Kami's own prose)
    after = buf.getvalue().split("What each column holds:", 1)[-1]
    code = ("kami.", "result =", "df =")
    bad = [
        l for l in after.splitlines() if len(l) > 100 and not any(m in l for m in code)
    ]
    assert bad == [], bad
