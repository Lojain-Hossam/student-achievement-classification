"""
main.py - runs the WHOLE project from start to end (same code as the notebook).
Usage (from the project folder):   python main.py
It saves every figure in figures/, every model in models/ and every metrics
file in metrics/.
"""
import matplotlib
matplotlib.use("Agg")          # save figures without opening windows
display = print

import os
import sys
import platform
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import sklearn

from config import SEED, TARGET, CLASS_NAMES, NUMERIC_COLS, MODELS_DIR, METRICS_DIR
from Pre_processing import (load_data, find_invalid_entries, clean_data, Preprocessor,
                            missing_values_table, label_encoder_problem)
import visualization as viz
import feature_selection as fs
import modeling as mdl

np.random.seed(SEED)
viz.set_style()
pd.set_option("display.width", 140)
print("Python", platform.python_version(), "| pandas", pd.__version__,
      "| scikit-learn", sklearn.__version__, "| seed", SEED)

train_raw, test_raw = load_data()
print("Train:", train_raw.shape, "| Test:", test_raw.shape)
print("Duplicated rows -> train:", train_raw.duplicated().sum(), "| test:", test_raw.duplicated().sum())
display(train_raw.head())

display(train_raw.describe().round(2))

missing = missing_values_table(train_raw, test_raw)
display(missing)
print("Rows with at least one missing value in train:", train_raw.isna().any(axis=1).sum(),
      f"({train_raw.isna().any(axis=1).mean()*100:.1f}%)")
viz.plot_missing_values(missing)

display(find_invalid_entries(train_raw))
display(find_invalid_entries(test_raw))

train_clean = clean_data(train_raw)
viz.plot_invalid_attendance(train_raw.dropna(subset=["Attendance"]),
                            train_clean.dropna(subset=["Attendance"]))

viz.plot_target_distribution(train_raw, test_raw)

viz.plot_numeric_distributions(train_clean)

viz.plot_numeric_boxplots(train_clean)
display(train_clean.groupby(TARGET)[NUMERIC_COLS].mean().reindex(CLASS_NAMES).round(2))

viz.plot_categorical_effects(train_clean)

viz.plot_hours_vs_attendance(train_clean)

viz.plot_commute_vs_distance(train_clean)

viz.plot_interaction_heatmap(train_clean)

prep = Preprocessor(engineer_features=False)
X_base, y = prep.fit_transform(train_raw)
print("Values used to fill the missing cells (learned from the TRAIN set):")
display(pd.Series(prep.fill_values, name="fill value").to_frame().T)

# compare: dropping the incomplete rows vs. filling them
kept = clean_data(train_raw).dropna().index
lr = mdl.make_model("Logistic Regression")
imputation = pd.DataFrame({
    "rows used for training": [len(kept), len(X_base)],
    "CV accuracy (Logistic Regression)": [mdl.cv_accuracy(lr, X_base.loc[kept], y.loc[kept]),
                                          mdl.cv_accuracy(lr, X_base, y)],
}, index=["dropna (delete rows)", "median / mode imputation"])
display(imputation.round(4))

display(label_encoder_problem("Parental_Involvement"))

# Same data encoded with LabelEncoder for every text column
from sklearn.preprocessing import LabelEncoder
from config import CATEGORICAL_COLS
filled = clean_data(train_raw)
for col, value in prep.fill_values.items():
    filled[col] = filled[col].fillna(value)
X_label = filled.drop(columns=[TARGET])
for col in CATEGORICAL_COLS:
    X_label[col] = LabelEncoder().fit_transform(X_label[col])

encoding = pd.DataFrame({
    "LabelEncoder (alphabetical)": [mdl.cv_accuracy(mdl.make_model(m), X_label, y) for m in mdl.MODEL_NAMES],
    "Ordinal + binary + one-hot (ours)": [mdl.cv_accuracy(mdl.make_model(m), X_base, y) for m in mdl.MODEL_NAMES],
}, index=mdl.MODEL_NAMES)
display(encoding.round(4))

prep_fe = Preprocessor(engineer_features=True)
X, y = prep_fe.fit_transform(train_raw)          # final training matrix
X_test, y_test = prep_fe.transform(test_raw)      # test set: transformed with TRAIN values
print("Train:", X.shape, "| Test:", X_test.shape, "| missing after preprocessing:",
      int(X.isna().sum().sum() + X_test.isna().sum().sum()))
display(X[["Hours_Studied", "Attendance", "Study_Effort", "Parental_Involvement",
           "Access_to_Resources", "Family_Income", "Home_Support"]].head())

engineering = pd.DataFrame({
    "Original features (23)": [mdl.cv_accuracy(mdl.make_model(m), X_base, y) for m in mdl.MODEL_NAMES],
    "+ Study_Effort, Home_Support (25)": [mdl.cv_accuracy(mdl.make_model(m), X, y) for m in mdl.MODEL_NAMES],
}, index=mdl.MODEL_NAMES)
engineering["difference"] = engineering.iloc[:, 1] - engineering.iloc[:, 0]
display(engineering.round(4))

viz.plot_correlation_heatmap(X, y)
scores = fs.filter_scores(X, y)
viz.plot_feature_target_association(scores)
display(scores.round(3))

scaling = mdl.compare_scalers(X, y)
display(scaling.round(4))
viz.plot_comparison_table(scaling, "5-fold CV accuracy with different scalings",
                          "12_scaling_comparison.png")

corr_features = fs.select_by_correlation(scores, threshold=0.05)
mi_features = fs.select_by_mutual_info(scores, top_k=10)
print(len(corr_features), "features with |Spearman r| > 0.05:", corr_features)
print(len(mi_features), "top features by mutual information:", mi_features)

judge = mdl.make_model("KNN").set_params(model__n_neighbors=15)
ga = fs.GeneticFeatureSelector(judge, population_size=30, generations=25,
                               mutation_rate=0.05, tournament_k=3, feature_penalty=0.002)
ga.fit(X, y)
ga_features = ga.selected_features
print(f"\nGA selected {len(ga_features)} features:", ga_features)
print("Fitness evaluations:", len(ga.cache), "out of", f"{2**X.shape[1]:,}", "possible subsets")
viz.plot_ga_history(ga.history)

feature_sets = {
    f"All ({X.shape[1]})": list(X.columns),
    f"Correlation filter ({len(corr_features)})": corr_features,
    f"Top-10 mutual info": mi_features,
    f"Genetic algorithm ({len(ga_features)})": ga_features,
}
set_table = mdl.compare_feature_sets(feature_sets, X, y)
display(set_table.round(4))
viz.plot_comparison_table(set_table, "5-fold CV accuracy of each model on each feature set",
                          "14_feature_set_comparison.png")

best_set = set_table.idxmax(axis=1)              # best feature set for every model
chosen_features = {m: feature_sets[best_set[m]] for m in mdl.MODEL_NAMES}
display(best_set.to_frame("chosen feature set"))

studies = {}
fig_numbers = {"Logistic Regression": 15, "SVM": 16, "KNN": 17, "Decision Tree": 18,
               "Random Forest": 19}

def run_study(name):
    features = chosen_features[name]
    table, best_params, best_cv = mdl.hyperparameter_study(name, X[features], y)
    p1, p2 = mdl.HYPERPARAMETERS[name]
    viz.plot_hyperparameter_study(table, p1, p2, name,
                                  f"{fig_numbers[name]}_hyperparameters_{mdl.file_name(name)}.png",
                                  best_params, best_cv)
    studies[name] = {"table": table, "best_params": best_params, "best_cv": best_cv}
    display(mdl.cv_grid(table, name).round(4))

run_study("Logistic Regression")

run_study("SVM")

run_study("KNN")

run_study("Decision Tree")

run_study("Random Forest")

weights_table = mdl.compare_class_weights(chosen_features, X, y)
display(weights_table.round(4))

final_models, results = {}, {}
for name in mdl.MODEL_NAMES:
    features = chosen_features[name]
    model = mdl.build_tuned_model(name, studies[name]["best_params"])
    model.fit(X[features], y)
    metrics = mdl.evaluate(model, X[features], y, X_test[features], y_test)
    metrics.update({
        "model": name,
        "hyperparameters_varied": list(mdl.HYPERPARAMETERS[name]),
        "best_hyperparameters": studies[name]["best_params"],
        "cv_accuracy": studies[name]["best_cv"],
        "feature_set": best_set[name],
        "features": features,
        "seed": SEED,
        "cv_folds": mdl.CV_FOLDS,
        "train_size": len(X),
        "test_size": len(X_test),
    })
    mdl.save_model(model, name)
    mdl.save_metrics(metrics, name)
    final_models[name], results[name] = model, metrics

summary = pd.DataFrame(results).T[["best_hyperparameters", "feature_set", "train_accuracy",
                                   "cv_accuracy", "test_accuracy", "test_precision_macro",
                                   "test_recall_macro", "test_f1_macro", "test_f1_weighted"]]
summary.to_csv(os.path.join(METRICS_DIR, "summary.csv"))
display(summary.sort_values("test_accuracy", ascending=False))

viz.plot_confusion_matrices({m: results[m]["confusion_matrix"] for m in mdl.MODEL_NAMES})

numeric = summary[["train_accuracy", "cv_accuracy", "test_accuracy", "test_f1_macro"]].astype(float)
viz.plot_model_comparison(numeric)
per_class_f1 = pd.DataFrame({m: {c: results[m]["per_class"][c]["f1-score"] for c in CLASS_NAMES}
                             for m in mdl.MODEL_NAMES}).T
display(per_class_f1.round(3))
viz.plot_per_class_f1(per_class_f1)

lr_model = final_models["Logistic Regression"].named_steps["model"]
coefs = pd.Series(lr_model.coef_[list(lr_model.classes_).index(2)],
                  index=chosen_features["Logistic Regression"])
viz.plot_feature_importance(coefs, "Logistic Regression: weights for the 'High' class "
                            "(standardized features)", "23_logistic_regression_weights.png")
rf_model = final_models["Random Forest"]
importance = pd.Series(rf_model.feature_importances_, index=chosen_features["Random Forest"])
viz.plot_feature_importance(importance, "Random Forest: feature importance",
                            "24_random_forest_importance.png")

best_name = summary["test_accuracy"].astype(float).idxmax()
print("Best model on the test set:", best_name)
print(pd.DataFrame(results[best_name]["per_class"]).T.round(3))
print("\nSaved models :", sorted(os.listdir(MODELS_DIR)))
print("Saved metrics:", sorted(os.listdir(METRICS_DIR)))
