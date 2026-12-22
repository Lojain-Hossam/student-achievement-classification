"""
Pre_processing.py
-----------------
Everything that turns the raw CSV files into a clean numeric table:

    1. load_data()                 read the train / test CSV files
    2. find_invalid_entries()      report values outside their valid range
    3. clean_data()                invalid values -> NaN, tidy the text values
    4. Preprocessor (class)        learns the imputation values from the TRAIN set only,
                                   then imputes, encodes and (optionally) adds new features
    5. add_engineered_features()   two new features built from existing ones

The Preprocessor is "fit" on the training data and then only "transform"s the test data.
This way, no information from the test set leaks into training.
"""
import numpy as np
import pandas as pd

from config import (TRAIN_FILE, TEST_FILE, TARGET, TARGET_MAPPING, NUMERIC_COLS,
                    VALID_RANGES, ORDINAL_MAPPINGS, BINARY_MAPPINGS, NOMINAL_COLS,
                    NOMINAL_CATEGORIES, CATEGORICAL_COLS)


# ======================================================================== 1. loading
def load_data():
    """Read the two provided files exactly as they are (NA -> NaN automatically)."""
    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)
    return train, test


# ======================================================================== 2. checking
def find_invalid_entries(df):
    """Return a table with every numeric value that is outside its valid range,
    and every categorical value that is not one of the allowed categories."""
    problems = []
    for col, (low, high) in VALID_RANGES.items():
        bad = df[(df[col] < low) | (df[col] > high)]
        for idx, value in bad[col].items():
            problems.append({"row": idx, "column": col, "value": value,
                             "valid range": f"{low} to {high}"})

    allowed = {**ORDINAL_MAPPINGS, **BINARY_MAPPINGS}
    for col in NOMINAL_COLS:
        allowed[col] = {c: 0 for c in NOMINAL_CATEGORIES[col]}
    for col, mapping in allowed.items():
        values = df[col].dropna()
        bad = values[~values.isin(list(mapping.keys()))]
        for idx, value in bad.items():
            problems.append({"row": idx, "column": col, "value": value,
                             "valid range": ", ".join(mapping.keys())})
    return pd.DataFrame(problems)


# ======================================================================== 3. cleaning
def clean_data(df):
    """Make a cleaned COPY of the data:
       - remove extra spaces and fix the capitalisation of text values ("  low" -> "Low")
       - numeric values outside their valid range become NaN (they are then imputed
         like any other missing value, instead of deleting the whole student)."""
    df = df.copy()
    for col in CATEGORICAL_COLS:
        df[col] = df[col].apply(lambda v: v.strip().title() if isinstance(v, str) else v)
    for col in NUMERIC_COLS:
        low, high = VALID_RANGES[col]
        df.loc[(df[col] < low) | (df[col] > high), col] = np.nan
    return df


# ======================================================================== 5. new features
def add_engineered_features(X):
    """Feature engineering: two new columns that combine existing ones.

    Study_Effort  = Hours_Studied * Attendance / 100
                    -> the hours of study that really count: a student who studies a lot
                       but attends few classes gets a smaller value.
    Home_Support  = Parental_Involvement + Access_to_Resources + Family_Income
                    -> one score (0 to 6) for how much support the student gets at home.

    Tree models and KNN can only look at one feature (or one distance) at a time, so a
    column that already sums several weak signals helps them (see the report)."""
    X = X.copy()
    X["Study_Effort"] = X["Hours_Studied"] * X["Attendance"] / 100
    X["Home_Support"] = (X["Parental_Involvement"] + X["Access_to_Resources"]
                         + X["Family_Income"])
    return X


# ======================================================================== 4. the pipeline
class Preprocessor:
    """Imputation + encoding, learned on the training set only.

    Usage:
        prep = Preprocessor(engineer_features=True)
        X_train, y_train = prep.fit_transform(train_df)
        X_test,  y_test  = prep.transform(test_df)
    """

    def __init__(self, engineer_features=True):
        self.engineer_features = engineer_features
        self.fill_values = {}          # column -> value used to fill its NaNs

    # ------------------------------------------------------------- learn from train
    def fit(self, df):
        df = clean_data(df)
        for col in NUMERIC_COLS:
            # median: not affected by extreme values (robust), and keeps whole numbers
            self.fill_values[col] = df[col].median()
        for col in CATEGORICAL_COLS:
            # mode: the most frequent category
            self.fill_values[col] = df[col].mode()[0]
        return self

    # ------------------------------------------------------------- apply to any set
    def transform(self, df):
        df = clean_data(df)

        # (a) imputation with the values learned from the training set
        for col, value in self.fill_values.items():
            df[col] = df[col].fillna(value)

        # (b) encoding
        X = df.drop(columns=[TARGET])
        for col, mapping in {**ORDINAL_MAPPINGS, **BINARY_MAPPINGS}.items():
            X[col] = X[col].map(mapping)
        for col in NOMINAL_COLS:
            # One-Hot: one 0/1 column per category (fixed list -> same columns in train & test)
            for category in NOMINAL_CATEGORIES[col]:
                X[f"{col}_{category}"] = (X[col] == category).astype(int)
            X = X.drop(columns=[col])

        # (c) optional feature engineering
        if self.engineer_features:
            X = add_engineered_features(X)

        X = X.astype(float)
        y = df[TARGET].map(TARGET_MAPPING)
        return X, y

    def fit_transform(self, df):
        return self.fit(df).transform(df)


# ======================================================================== helpers
def missing_values_table(train, test):
    """Number and percentage of missing values per column, for both files."""
    table = pd.DataFrame({
        "train_missing": train.isna().sum(),
        "train_%": (train.isna().mean() * 100).round(2),
        "test_missing": test.isna().sum(),
        "test_%": (test.isna().mean() * 100).round(2),
    })
    return table[(table.train_missing > 0) | (table.test_missing > 0)].sort_values(
        "train_missing", ascending=False)


def label_encoder_problem(column="Parental_Involvement"):
    """Show why LabelEncoder is wrong for ordinal columns:
    it numbers the categories alphabetically, not by their meaning."""
    from sklearn.preprocessing import LabelEncoder
    categories = list(ORDINAL_MAPPINGS[column].keys())
    lbl = LabelEncoder().fit(categories)
    return pd.DataFrame({
        "category": categories,
        "LabelEncoder (alphabetical)": lbl.transform(categories),
        "Our ordinal mapping": [ORDINAL_MAPPINGS[column][c] for c in categories],
    })
