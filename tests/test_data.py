import pandas as pd
import pytest

from src.data import FEATURES, SENSITIVE_FEATURES, TARGET, encode, load_raw, load_splits


def test_raw_dataset_shape_and_target():
    df = load_raw()
    assert df.shape == (1000, 21)
    assert set(df[TARGET].unique()) == {0, 1}
    assert df[TARGET].mean() == pytest.approx(0.30)
    assert not df.isna().any().any(), "every code must be decoded"


def test_sensitive_features_excluded_from_model():
    for col in SENSITIVE_FEATURES:
        assert col not in FEATURES


def test_split_is_stratified_and_disjoint():
    X_train, y_train, X_test, y_test, train_df, test_df = load_splits()
    assert len(X_train) == 800 and len(X_test) == 200
    assert abs(y_train.mean() - y_test.mean()) < 0.02
    assert list(X_train.columns) == FEATURES


def test_encode_rejects_unknown_category():
    df = load_raw().head(1).copy()
    df.loc[df.index[0], "purpose"] = "spaceship"
    with pytest.raises(ValueError):
        encode(df)


def test_encode_is_numeric():
    X = encode(load_raw().head(20))
    assert all(pd.api.types.is_numeric_dtype(t) for t in X.dtypes)
