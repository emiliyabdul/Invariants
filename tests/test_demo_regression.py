import numpy as np
import pandas as pd
import pytest

from demo.regression import (ElementCountBaseline, leaked_fraction, make_splits, material_groups,
                             oof_predict, strata_table)


def _toy(n=60, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"number_of_elements": rng.integers(2, 8, n), "f": rng.normal(size=n)})
    df["critical_temp"] = df["number_of_elements"] * 10.0
    return df


def test_material_groups_identical_features_share_id():
    df = pd.DataFrame({"a": [1, 1, 2], "b": [3, 3, 4], "critical_temp": [5.0, 6.0, 7.0]})
    g = material_groups(df)
    assert g[0] == g[1] != g[2]


def test_random_split_leaks_duplicates_grouped_split_does_not():
    base = _toy(30)
    df = pd.concat([base, base], ignore_index=True)  # every material appears twice
    groups = material_groups(df)
    assert leaked_fraction(make_splits("random", len(df)), groups) > 0
    assert leaked_fraction(make_splits("grouped", len(df), groups), groups) == 0


def test_splits_cover_every_row_exactly_once():
    for kind in ("random", "grouped"):
        splits = make_splits(kind, 50, groups=np.arange(50) % 10)
        test_idx = np.concatenate([te for _, te in splits])
        assert sorted(test_idx) == list(range(50))
        assert all(set(tr).isdisjoint(te) for tr, te in splits)


def test_unknown_split_kind_raises():
    with pytest.raises(ValueError):
        make_splits("bogus", 10)


def test_baseline_predicts_group_mean_and_clips_counts():
    X = np.array([[2], [2], [7], [9]], float)
    y = np.array([1.0, 3.0, 10.0, 20.0])
    pred = ElementCountBaseline().fit(X, y).predict(np.array([[2], [7], [12]], float))
    assert pred.tolist() == [2.0, 15.0, 15.0]  # 9 folds into 7; 12 folds into 7


def test_baseline_r2_is_zero_inside_a_stratum():
    df = _toy(600)
    y = df["critical_temp"].to_numpy() + np.random.default_rng(1).normal(0, 5, len(df))
    X = df[["number_of_elements"]].to_numpy(float)
    pred = oof_predict(ElementCountBaseline, X, y, make_splits("random", len(df)))
    t = strata_table(y, pred, df["number_of_elements"].to_numpy(), "baseline")
    assert t.loc[t.stratum == "all", "r2"].iloc[0] > 0.5
    assert (t.loc[t.stratum != "all", "r2"].abs() < 0.1).all()


def test_oof_predict_covers_all_rows():
    df = _toy()
    X, y = df[["number_of_elements"]].to_numpy(float), df["critical_temp"].to_numpy()
    pred = oof_predict(ElementCountBaseline, X, y, make_splits("random", len(df)))
    assert pred.shape == y.shape and np.isfinite(pred).all()


def test_verify_alignment_accepts_match_and_rejects_mismatch():
    from demo.formulas import verify_alignment
    raw = pd.DataFrame({"number_of_elements": [2, 1], "critical_temp": [5.0, 7.0]})
    good = pd.DataFrame({"Cu": [1, 1], "O": [1, 0], "critical_temp": [5.0, 7.0], "material": ["CuO", "Cu"]})
    verify_alignment(raw, good)
    with pytest.raises(ValueError, match="critical_temp"):
        verify_alignment(raw, good.assign(critical_temp=[5.0, 8.0]))
    with pytest.raises(ValueError, match="element count"):
        verify_alignment(raw, good.assign(O=[0, 1]))
    with pytest.raises(ValueError, match="row count"):
        verify_alignment(raw, good.iloc[:1])


def test_attach_formulas_covers_every_cleaned_row_once():
    from demo.export import attach_formulas
    raw = pd.DataFrame({"number_of_elements": [2, 2, 1], "f": [1.0, 1.0, 5.0],
                        "critical_temp": [10.0, 20.0, 3.0]})
    formulas = pd.DataFrame({"Cu": [1, 1, 1], "O": [1, 1, 0], "critical_temp": [10.0, 20.0, 3.0],
                             "material": ["CuO", "CuO", "Cu"]})
    cleaned = pd.DataFrame({"number_of_elements": [2, 1], "f": [1.0, 5.0], "critical_temp": [15.0, 3.0]})
    meta = attach_formulas(raw, formulas, cleaned)
    assert [m["formulas"] for m in meta] == [["CuO"], ["Cu"]]
    assert meta[0]["tc_measurements"] == [10.0, 20.0]
    with pytest.raises(ValueError, match="line up"):
        attach_formulas(raw, formulas, cleaned.iloc[:1])


def test_pretty_formula_drops_only_implicit_one():
    from demo.formulas import pretty_formula
    assert pretty_formula("Mg1B2") == "MgB2"
    assert pretty_formula("Ba0.2La1.8Cu1O4") == "Ba0.2La1.8CuO4"
    assert pretty_formula("Y1Ba2Cu3O7") == "YBa2Cu3O7"
    assert pretty_formula("La10Cu1") == "La10Cu"
    assert pretty_formula("Nb3Sn1") == "Nb3Sn"


def test_material_name_and_query_elements():
    from demo.names import material_name, query_elements
    assert material_name(["MgB2"], {"Mg": 1, "B": 2}) == "magnesium diboride"
    assert material_name(["Pb"], {"Pb": 1}) == "lead"
    assert material_name(["Ba2Cu3O7"], {"Ba": 2, "Cu": 3, "O": 7}) is None
    assert query_elements("Copper Oxide") == {"Cu", "O"}
    assert query_elements("copper-oxygen") == {"Cu", "O"}
    assert query_elements("ybco") is None and query_elements("MgB2") is None
