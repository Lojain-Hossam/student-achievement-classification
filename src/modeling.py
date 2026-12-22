"""
modeling.py
-----------
The five classification models, the two hyperparameters we vary for each one,
cross-validation, final evaluation on the test set and saving the results.

Scale-sensitive models (Logistic Regression, SVM, KNN) are wrapped in a Pipeline with a
StandardScaler. Inside cross-validation, the Pipeline fits the scaler on the training
folds only, so the validation fold never influences the scaling (no data leakage).
Trees do not need scaling: they only compare a feature with a threshold.
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import SEED, CV_FOLDS, CLASS_NAMES, MODELS_DIR, METRICS_DIR

CV = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)


# ======================================================================== the models
def make_model(name, scaler="standard"):
    """Return a new (untrained) model with its default settings."""
    scale = StandardScaler() if scaler == "standard" else MinMaxScaler()
    if name == "Logistic Regression":
        return Pipeline([("scaler", scale),
                         ("model", LogisticRegression(solver="saga", max_iter=5000,
                                                      random_state=SEED))])
    if name == "SVM":
        return Pipeline([("scaler", scale), ("model", SVC(random_state=SEED))])
    if name == "KNN":
        return Pipeline([("scaler", scale), ("model", KNeighborsClassifier())])
    if name == "Decision Tree":
        return DecisionTreeClassifier(random_state=SEED)
    if name == "Random Forest":
        return RandomForestClassifier(random_state=SEED, n_jobs=-1)
    raise ValueError(name)


MODEL_NAMES = ["Logistic Regression", "SVM", "KNN", "Decision Tree", "Random Forest"]
SCALED_MODELS = ["Logistic Regression", "SVM", "KNN"]

# The two hyperparameters varied for every model (project requirement).
HYPERPARAMETERS = {
    # l1_ratio = 0 -> L2 (Ridge) penalty, 1 -> L1 (Lasso) penalty, 0.5 -> a mix of both
    "Logistic Regression": {"C": [0.001, 0.01, 0.1, 1, 10, 100],
                            "l1_ratio": [0, 0.5, 1]},
    "SVM": {"C": [0.01, 0.1, 1, 10, 100],
            "kernel": ["linear", "rbf", "poly"]},
    "KNN": {"n_neighbors": [1, 3, 5, 9, 15, 25, 41, 61],
            "weights": ["uniform", "distance"]},
    "Decision Tree": {"max_depth": [2, 4, 6, 8, 10, 15, None],
                      "min_samples_leaf": [1, 10, 50]},
    "Random Forest": {"n_estimators": [10, 50, 100, 300],
                      "max_depth": [4, 8, 12, 20, None]},
}


def _grid_for(name):
    """Pipeline parameters need the 'model__' prefix."""
    prefix = "model__" if name in SCALED_MODELS else ""
    return {prefix + p: v for p, v in HYPERPARAMETERS[name].items()}


def _strip(params):
    return {k.replace("model__", ""): v for k, v in params.items()}


# ======================================================================== experiments
def cv_accuracy(model, X, y):
    return cross_val_score(model, X, y, cv=CV, n_jobs=-1).mean()


def compare_feature_sets(feature_sets, X, y, model_names=MODEL_NAMES):
    """CV accuracy of every (default) model on every feature set -> table."""
    table = pd.DataFrame(index=model_names, columns=list(feature_sets), dtype=float)
    for name in model_names:
        for set_name, features in feature_sets.items():
            table.loc[name, set_name] = cv_accuracy(make_model(name), X[features], y)
    return table


def compare_scalers(X, y):
    """Min-Max normalization vs. standardization for the scale-sensitive models."""
    rows = {}
    for name in SCALED_MODELS:
        rows[name] = {"No scaling": cv_accuracy(make_model(name).set_params(scaler=None), X, y),
                      "Min-Max [0,1]": cv_accuracy(make_model(name, "minmax"), X, y),
                      "Standard (z-score)": cv_accuracy(make_model(name, "standard"), X, y)}
    return pd.DataFrame(rows).T


def hyperparameter_study(name, X, y):
    """Grid search over the two hyperparameters with 5-fold CV.
    Returns (results table, best parameters, best CV accuracy)."""
    start = time.time()
    search = GridSearchCV(make_model(name), _grid_for(name), cv=CV, scoring="accuracy",
                          return_train_score=True, n_jobs=-1)
    search.fit(X, y)
    p1, p2 = HYPERPARAMETERS[name]
    res = search.cv_results_
    params = [_strip(p) for p in res["params"]]       # real Python values (None stays None)
    table = pd.DataFrame({
        p1: pd.Series([p[p1] for p in params], dtype=object),
        p2: pd.Series([p[p2] for p in params], dtype=object),
        "mean_train": res["mean_train_score"],
        "mean_cv": res["mean_test_score"],
        "std_cv": res["std_test_score"],
        "fit_time_s": res["mean_fit_time"],
    })
    # sort in the same order as the grid lists, then show None as the text "None"
    table["order1"] = [HYPERPARAMETERS[name][p1].index(v) for v in table[p1]]
    table["order2"] = [HYPERPARAMETERS[name][p2].index(v) for v in table[p2]]
    table = table.sort_values(["order2", "order1"]).drop(columns=["order1", "order2"])
    table = table.reset_index(drop=True)
    for p in (p1, p2):
        table[p] = table[p].apply(lambda v: "None" if v is None else v).astype(object)
    print(f"{name}: {len(table)} combinations x {CV_FOLDS} folds in "
          f"{time.time() - start:.0f}s -> best {_strip(search.best_params_)} "
          f"CV accuracy {search.best_score_:.4f}")
    return table, _strip(search.best_params_), search.best_score_


def build_tuned_model(name, best_params):
    model = make_model(name)
    prefix = "model__" if name in SCALED_MODELS else ""
    return model.set_params(**{prefix + k: v for k, v in best_params.items()})


# ======================================================================== evaluation
def evaluate(model, X_train, y_train, X_test, y_test):
    """All metrics of a trained model."""
    pred_train = model.predict(X_train)
    pred = model.predict(X_test)
    report = classification_report(y_test, pred, target_names=CLASS_NAMES, output_dict=True,
                                   zero_division=0)
    return {
        "train_accuracy": accuracy_score(y_train, pred_train),
        "test_accuracy": accuracy_score(y_test, pred),
        "test_precision_macro": precision_score(y_test, pred, average="macro", zero_division=0),
        "test_recall_macro": recall_score(y_test, pred, average="macro", zero_division=0),
        "test_f1_macro": f1_score(y_test, pred, average="macro"),
        "test_f1_weighted": f1_score(y_test, pred, average="weighted"),
        "per_class": {c: {k: report[c][k] for k in ["precision", "recall", "f1-score", "support"]}
                      for c in CLASS_NAMES},
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }


# ======================================================================== saving
def _to_json(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return round(float(value), 6)
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {k: _to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json(v) for v in value]
    return value


def file_name(name):
    return name.lower().replace(" ", "_")


def save_model(model, name):
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, f"{file_name(name)}.joblib")
    joblib.dump(model, path, compress=3)      # compressed: smaller files
    return path


def save_metrics(metrics, name):
    os.makedirs(METRICS_DIR, exist_ok=True)
    path = os.path.join(METRICS_DIR, f"{file_name(name)}_metrics.json")
    with open(path, "w") as f:
        json.dump(_to_json(metrics), f, indent=2)
    return path


def cv_grid(table, name, value="mean_cv"):
    """2-D table (param1 x param2) of the CV accuracy, kept in the grid order."""
    p1, p2 = HYPERPARAMETERS[name]
    shown = lambda values: ["None" if v is None else v for v in values]
    grid = table.pivot_table(index=p1, columns=p2, values=value, sort=False)
    return grid.reindex(index=shown(HYPERPARAMETERS[name][p1]),
                        columns=shown(HYPERPARAMETERS[name][p2]))


def compare_class_weights(chosen_features, X, y, model_names=("Logistic Regression", "SVM",
                                                              "Decision Tree", "Random Forest")):
    """Imbalance handling: class_weight=None vs 'balanced' (rare classes get bigger weight).
    Scored with macro F1, which treats the 3 classes equally."""
    rows = {}
    for name in model_names:
        prefix = "model__" if name in SCALED_MODELS else ""
        row = {}
        for weight in [None, "balanced"]:
            model = make_model(name).set_params(**{prefix + "class_weight": weight})
            row[f"class_weight={weight}"] = cross_val_score(
                model, X[chosen_features[name]], y, cv=CV, scoring="f1_macro", n_jobs=-1).mean()
        rows[name] = row
    return pd.DataFrame(rows).T
