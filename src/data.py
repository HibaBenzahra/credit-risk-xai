"""Loading, decoding and encoding of the Statlog German Credit dataset (UCI).

The raw file uses symbolic codes (A11, A34, ...). We decode them into readable labels,
then encode each categorical feature as an ordinal integer. Keeping one column per
original attribute (instead of one-hot) gives SHAP explanations at the level a credit
analyst reasons about ("checking account status") rather than per dummy column.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_PATH, RANDOM_STATE, TEST_SIZE

RAW_COLUMNS = [
    "checking_status", "duration", "credit_history", "purpose", "credit_amount",
    "savings_status", "employment", "installment_rate", "personal_status", "other_parties",
    "residence_since", "property_magnitude", "age", "other_payment_plans", "housing",
    "existing_credits", "job", "num_dependents", "own_telephone", "foreign_worker", "target",
]

# code -> readable label. The order of each dict defines the ordinal encoding.
CATEGORIES: dict[str, dict[str, str]] = {
    "checking_status": {"A11": "<0", "A12": "0<=X<200", "A13": ">=200", "A14": "no checking"},
    "credit_history": {
        "A30": "no credits/all paid", "A31": "all paid", "A32": "existing paid",
        "A33": "delayed previously", "A34": "critical/other existing credit",
    },
    "purpose": {
        "A40": "new car", "A41": "used car", "A42": "furniture/equipment", "A43": "radio/tv",
        "A44": "domestic appliance", "A45": "repairs", "A46": "education", "A47": "vacation",
        "A48": "retraining", "A49": "business", "A410": "other",
    },
    "savings_status": {
        "A61": "<100", "A62": "100<=X<500", "A63": "500<=X<1000", "A64": ">=1000",
        "A65": "no known savings",
    },
    "employment": {"A71": "unemployed", "A72": "<1", "A73": "1<=X<4", "A74": "4<=X<7", "A75": ">=7"},
    "personal_status": {
        "A91": "male div/sep", "A92": "female div/dep/mar", "A93": "male single",
        "A94": "male mar/wid", "A95": "female single",
    },
    "other_parties": {"A101": "none", "A102": "co applicant", "A103": "guarantor"},
    "property_magnitude": {
        "A121": "real estate", "A122": "life insurance", "A123": "car", "A124": "no known property",
    },
    "other_payment_plans": {"A141": "bank", "A142": "stores", "A143": "none"},
    "housing": {"A151": "rent", "A152": "own", "A153": "for free"},
    "job": {
        "A171": "unemp/unskilled non res", "A172": "unskilled resident", "A173": "skilled",
        "A174": "high qualif/self emp/mgmt",
    },
    "own_telephone": {"A191": "none", "A192": "yes"},
    "foreign_worker": {"A201": "yes", "A202": "no"},
}

# Sensitive attributes deliberately EXCLUDED from the model (fairness / anti-discrimination):
# personal_status encodes sex + marital status, foreign_worker encodes nationality.
SENSITIVE_FEATURES = ["personal_status", "foreign_worker"]

NUMERIC_FEATURES = [
    "duration", "credit_amount", "installment_rate", "residence_since", "age",
    "existing_credits", "num_dependents",
]
CATEGORICAL_FEATURES = [c for c in CATEGORIES if c not in SENSITIVE_FEATURES]
FEATURES = [c for c in RAW_COLUMNS[:-1] if c not in SENSITIVE_FEATURES]
TARGET = "default"

# label -> integer code, used to encode readable inputs (API requests, simulated traffic)
LABEL_TO_CODE: dict[str, dict[str, int]] = {
    col: {label: i for i, label in enumerate(mapping.values())} for col, mapping in CATEGORIES.items()
}
CODE_TO_LABEL: dict[str, dict[int, str]] = {
    col: {i: label for label, i in m.items()} for col, m in LABEL_TO_CODE.items()
}


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    """Return the dataset with readable labels and a binary `default` target (1 = bad credit)."""
    df = pd.read_csv(path, sep=r"\s+", header=None, names=RAW_COLUMNS)
    for col, mapping in CATEGORIES.items():
        df[col] = df[col].map(mapping)
    df[TARGET] = (df.pop("target") == 2).astype(int)
    return df


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """Readable labels -> model matrix (ordinal integers), restricted to model FEATURES."""
    out = df[FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        codes = out[col].map(LABEL_TO_CODE[col])
        if codes.isna().any():
            bad = out.loc[codes.isna(), col].unique().tolist()
            raise ValueError(f"Unknown category for {col}: {bad}")
        out[col] = codes.astype(int)
    for col in NUMERIC_FEATURES:
        out[col] = pd.to_numeric(out[col]).astype(float)
    return out


def load_splits():
    """Stratified train/test split, returning encoded X and y plus the readable test frame."""
    df = load_raw()
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df[TARGET]
    )
    return (
        encode(train_df), train_df[TARGET].to_numpy(),
        encode(test_df), test_df[TARGET].to_numpy(),
        train_df.reset_index(drop=True), test_df.reset_index(drop=True),
    )
