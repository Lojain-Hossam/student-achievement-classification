"""
visualization.py
----------------
Every figure of the project. Each function draws one figure, saves it as a PNG in
the "figures" folder (so the report can use it) and shows it (in the notebook).
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import (FIGURES_DIR, TARGET, CLASS_NAMES, CLASS_COLORS, MAIN_COLOR, GREY,
                    NUMERIC_COLS, ORDINAL_MAPPINGS, BINARY_MAPPINGS, NOMINAL_CATEGORIES)

PALETTE = [CLASS_COLORS[c] for c in CLASS_NAMES]


def set_style():
    """One clean, consistent style for all figures."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#cccccc", "grid.color": "#ececec",
        "axes.titleweight": "bold", "axes.titlesize": 12, "font.size": 10,
    })


def save(fig, name):
    """Save the figure in the figures folder and show it."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, name)
    fig.savefig(path)
    plt.show()
    plt.close(fig)
    return path


# ===================================================================== data understanding
def plot_target_distribution(train, test):
    counts = pd.DataFrame({
        "Train": train[TARGET].value_counts().reindex(CLASS_NAMES),
        "Test": test[TARGET].value_counts().reindex(CLASS_NAMES),
    })
    shares = counts / counts.sum() * 100
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, split in zip(axes, ["Train", "Test"]):
        bars = ax.bar(CLASS_NAMES, counts[split], color=PALETTE, width=0.6)
        for bar, n, p in zip(bars, counts[split], shares[split]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{n:,}\n({p:.1f}%)", ha="center", va="bottom", fontsize=9)
        ax.set_title(f"{split} set ({counts[split].sum():,} students)")
        ax.set_ylabel("Number of students")
        ax.set_ylim(0, counts[split].max() * 1.25)
    fig.suptitle("Target classes are imbalanced: Medium is more than half of the data",
                 fontweight="bold", y=1.02)
    return save(fig, "01_target_distribution.png")


def plot_missing_values(missing_table):
    data = missing_table.sort_values("train_missing")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(data))
    ax.barh(y + 0.2, data["train_missing"], height=0.4, color=MAIN_COLOR, label="Train")
    ax.barh(y - 0.2, data["test_missing"], height=0.4, color=GREY, label="Test")
    ax.set_yticks(y, data.index)
    for i, (a, b) in enumerate(zip(data["train_missing"], data["test_missing"])):
        ax.text(a + 0.8, i + 0.2, str(a), va="center", fontsize=8)
        if b:
            ax.text(b + 0.8, i - 0.2, str(b), va="center", fontsize=8, color="#555555")
    ax.set_xlabel("Number of missing values (NA)")
    ax.set_title("Missing values per column")
    ax.legend(loc="lower right")
    return save(fig, "02_missing_values.png")


def plot_invalid_attendance(raw, cleaned):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=False)
    sns.boxplot(x=raw["Attendance"], ax=axes[0], color=GREY, flierprops={"markersize": 4})
    axes[0].set_title("Attendance before cleaning")
    axes[0].annotate("-91 % : impossible value", xy=(-91, 0), xytext=(-80, -0.3),
                     arrowprops={"arrowstyle": "->", "color": "#d1495b"}, color="#d1495b")
    sns.boxplot(x=cleaned["Attendance"], ax=axes[1], color=MAIN_COLOR)
    axes[1].set_title("Attendance after cleaning (valid range 0-100)")
    for ax in axes:
        ax.set_xlabel("Attendance (%)")
    return save(fig, "03_invalid_attendance.png")


def plot_numeric_distributions(df):
    """Continuous features -> density curves; small whole-number features -> % bars."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for ax, col in zip(axes.ravel(), NUMERIC_COLS):
        values = df[[col, TARGET]].dropna()
        if values[col].nunique() > 15:
            sns.kdeplot(data=values, x=col, hue=TARGET, hue_order=CLASS_NAMES, palette=PALETTE,
                        common_norm=False, fill=True, alpha=0.18, linewidth=2, ax=ax,
                        cut=0, bw_adjust=1.2)
            ax.set_ylabel("Density")
        else:
            values[col] = values[col].astype(int)
            share = (values.groupby(TARGET)[col].value_counts(normalize=True) * 100
                     ).rename("pct").reset_index()
            sns.barplot(data=share, x=col, y="pct", hue=TARGET, hue_order=CLASS_NAMES,
                        palette=PALETTE, ax=ax, width=0.8)
            ax.set_ylabel("% of the class")
        ax.set_title(col)
        ax.set_xlabel("")
        legend = ax.get_legend()
        if legend is not None:
            if ax is axes[0, 0]:
                legend.set_title("Achievement")
            else:
                legend.remove()
    fig.suptitle("Distribution of the numeric features for each achievement level",
                 fontweight="bold")
    fig.tight_layout()
    return save(fig, "04_numeric_distributions.png")


def plot_numeric_boxplots(df):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for ax, col in zip(axes.ravel(), NUMERIC_COLS):
        sns.boxplot(data=df, x=TARGET, y=col, order=CLASS_NAMES, hue=TARGET,
                    hue_order=CLASS_NAMES, palette=PALETTE, ax=ax, width=0.55,
                    flierprops={"markersize": 2}, legend=False)
        ax.set_title(col)
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle("Attendance and Hours_Studied separate the classes; Sleep and "
                 "Physical activity do not", fontweight="bold")
    fig.tight_layout()
    return save(fig, "05_numeric_boxplots.png")


def plot_categorical_effects(df):
    """For each categorical feature: % of students in each class, per category."""
    orders = {**{c: list(m) for c, m in ORDINAL_MAPPINGS.items()},
              **{c: list(m) for c, m in BINARY_MAPPINGS.items()},
              **NOMINAL_CATEGORIES}
    cols = list(orders)
    fig, axes = plt.subplots(4, 4, figsize=(15, 13))
    for ax, col in zip(axes.ravel(), cols):
        table = pd.crosstab(df[col], df[TARGET], normalize="index").reindex(
            index=orders[col], columns=CLASS_NAMES) * 100
        bottom = np.zeros(len(table))
        for cls in CLASS_NAMES:
            ax.bar(range(len(table)), table[cls], bottom=bottom, color=CLASS_COLORS[cls],
                   width=0.65, edgecolor="white", linewidth=1.5, label=cls)
            bottom += table[cls].values
        ax.set_xticks(range(len(table)), [str(i)[:12] for i in table.index], fontsize=8.5)
        ax.set_title(col, fontsize=10.5)
        ax.set_ylim(0, 100)
    for ax in axes.ravel()[len(cols):]:
        ax.axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="lower right", bbox_to_anchor=(0.97, 0.08),
               title="Achievement", fontsize=11, title_fontsize=11)
    fig.suptitle("Share of each achievement level (%) inside every category",
                 fontweight="bold", fontsize=14)
    fig.tight_layout()
    return save(fig, "06_categorical_effects.png")


def plot_correlation_heatmap(X, y):
    data = X.copy()
    data["ACHIEVEMENT"] = y
    corr = data.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(13, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True,
                fmt=".2f", annot_kws={"size": 6.5}, linewidths=0.5, linecolor="white",
                cbar_kws={"shrink": 0.6, "label": "Spearman correlation"}, ax=ax)
    ax.set_title("Correlation between all encoded features and the target (last row)")
    return save(fig, "07_correlation_heatmap.png")


def plot_feature_target_association(scores):
    """scores: DataFrame with columns 'Spearman |r|' and 'Mutual information'."""
    data = scores.sort_values("Spearman |r|")
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), sharey=True)
    axes[0].barh(data.index, data["Spearman |r|"], color=MAIN_COLOR)
    axes[0].set_title("|Spearman correlation| with the target")
    axes[1].barh(data.index, data["Mutual information"], color="#00b894")
    axes[1].set_title("Mutual information with the target")
    for ax, col in zip(axes, ["Spearman |r|", "Mutual information"]):
        for i, v in enumerate(data[col]):
            ax.text(v, i, f" {v:.3f}", va="center", fontsize=7.5)
        ax.set_xlim(0, data[col].max() * 1.18)
    fig.suptitle("How strongly each feature is related to the achievement level",
                 fontweight="bold")
    fig.tight_layout()
    return save(fig, "08_feature_target_association.png")


def plot_commute_vs_distance(df):
    table = pd.crosstab(df["Commute_Mode"], df["Distance_from_Home"], normalize="index")
    table = table.reindex(index=NOMINAL_CATEGORIES["Commute_Mode"],
                          columns=["Near", "Moderate", "Far"]) * 100
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    sns.heatmap(table, annot=True, fmt=".0f", cmap="Blues", cbar=False, ax=axes[0],
                linewidths=1, linecolor="white")
    axes[0].set_title("Distance from home (% of each commute mode)")
    axes[0].set_ylabel("")
    ach = pd.crosstab(df["Commute_Mode"], df[TARGET], normalize="index").reindex(
        index=NOMINAL_CATEGORIES["Commute_Mode"], columns=CLASS_NAMES) * 100
    sns.heatmap(ach, annot=True, fmt=".0f", cmap="Blues", cbar=False, ax=axes[1],
                linewidths=1, linecolor="white")
    axes[1].set_title("Achievement level (% of each commute mode)")
    axes[1].set_ylabel("")
    fig.suptitle("Commute_Mode depends on distance, but barely changes achievement",
                 fontweight="bold", y=1.03)
    return save(fig, "09_commute_vs_distance.png")


def plot_hours_vs_attendance(df):
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for cls in CLASS_NAMES:
        part = df[df[TARGET] == cls]
        jitter = np.random.default_rng(0).uniform(-0.4, 0.4, size=(len(part), 2))
        ax.scatter(part["Attendance"] + jitter[:, 0], part["Hours_Studied"] + jitter[:, 1],
                   s=9, alpha=0.55,
                   color=CLASS_COLORS[cls], label=cls, edgecolors="none")
    ax.set_xlabel("Attendance (%)")
    ax.set_ylabel("Hours studied per week")
    ax.set_title("The two strongest features together: classes form diagonal bands")
    ax.legend(title="Achievement", markerscale=2.5)
    return save(fig, "10_hours_vs_attendance.png")


def plot_interaction_heatmap(df):
    """Mean share of 'High' students for each Motivation x Parental involvement pair."""
    data = df.copy()
    data["is_high"] = (data[TARGET] == "High") * 100
    order = ["Low", "Medium", "High"]
    table = data.pivot_table(index="Parental_Involvement", columns="Access_to_Resources",
                             values="is_high", aggfunc="mean").reindex(index=order[::-1],
                                                                       columns=order)
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    sns.heatmap(table, annot=True, fmt=".0f", cmap="Blues", ax=ax, linewidths=1,
                linecolor="white", cbar_kws={"label": "% of students with High level"})
    ax.set_title("Support factors add up: % High achievers")
    return save(fig, "11_support_interaction.png")


# ===================================================================== preprocessing results
def plot_comparison_table(table, title, name, fmt=".3f", cmap="Blues"):
    """Heatmap of a small table of scores (e.g. models x feature sets)."""
    fig, ax = plt.subplots(figsize=(1.9 * table.shape[1] + 2, 0.55 * table.shape[0] + 1.6))
    sns.heatmap(table.astype(float), annot=True, fmt=fmt, cmap=cmap, cbar=False, ax=ax,
                linewidths=1, linecolor="white", annot_kws={"size": 10})
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.setp(ax.get_xticklabels(), rotation=0)
    plt.setp(ax.get_yticklabels(), rotation=0)
    return save(fig, name)


def plot_ga_history(history, name="13_ga_convergence.png"):
    fig, ax1 = plt.subplots(figsize=(8.5, 4))
    gens = [h["generation"] for h in history]
    ax1.plot(gens, [h["best_accuracy"] for h in history], color=MAIN_COLOR, lw=2,
             marker="o", ms=4, label="Best individual (CV accuracy)")
    ax1.plot(gens, [h["mean_accuracy"] for h in history], color=GREY, lw=2,
             label="Population average")
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("CV accuracy of KNN")
    ax1.set_title("Genetic algorithm: the population improves generation after generation")
    for h in history[::max(1, len(history) // 6)] + [history[-1]]:
        ax1.annotate(f"{h['n_features']} feat.", (h["generation"], h["best_accuracy"]),
                     textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5)
    ax1.legend(loc="lower right")
    return save(fig, name)


# ===================================================================== modelling results
def plot_hyperparameter_study(results, param1, param2, model_name, name, best_params, best_cv):
    """results: DataFrame with columns param1, param2, mean_train, mean_cv.
    One line per value of param2; solid = cross-validation, dashed = training."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True)
    values2 = list(dict.fromkeys(results[param2]))
    colors = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647", "#008a17"]
    for ax, col, title in [(axes[0], "mean_train", "Training accuracy"),
                           (axes[1], "mean_cv", "Cross-validation accuracy (unseen folds)")]:
        for v, color in zip(values2, colors):
            part = results[results[param2] == v]
            ax.plot(range(len(part)), part[col], marker="o", ms=5, lw=2, color=color,
                    label=f"{param2} = {v}")
            ax.set_xticks(range(len(part)), [str(p) for p in part[param1]])
        ax.set_title(title)
        ax.set_xlabel(param1)
    axes[0].set_ylabel("Accuracy")
    axes[1].legend(fontsize=8.5, loc="best")
    fig.suptitle(f"{model_name}: effect of {param1} and {param2}   (best CV accuracy = "
                 f"{best_cv:.3f} at {param1}={best_params[param1]}, "
                 f"{param2}={best_params[param2]})", fontweight="bold", y=1.02)
    fig.tight_layout()
    return save(fig, name)


def plot_confusion_matrices(matrices, name="20_confusion_matrices.png"):
    """matrices: dict model name -> 3x3 confusion matrix (rows = true, cols = predicted)."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6))
    axes = axes.ravel()
    for ax, (model, cm) in zip(axes, matrices.items()):
        cm = np.array(cm)
        pct = cm / cm.sum(axis=1, keepdims=True) * 100
        labels = np.array([[f"{c}\n{p:.0f}%" for c, p in zip(r1, r2)]
                           for r1, r2 in zip(cm, pct)])
        sns.heatmap(pct, annot=labels, fmt="", cmap="Blues", vmin=0, vmax=100, cbar=False,
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax,
                    linewidths=1, linecolor="white", annot_kws={"size": 10.5})
        acc = np.trace(cm) / cm.sum()
        ax.set_title(f"{model}  (accuracy {acc:.3f})", fontsize=11)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
    for ax in axes[len(matrices):]:
        ax.axis("off")
    fig.suptitle("Confusion matrices on the test set (count and % of each true class)",
                 fontweight="bold")
    fig.tight_layout()
    return save(fig, name)


def plot_model_comparison(summary, name="21_model_comparison.png"):
    """summary: DataFrame indexed by model with columns train_accuracy, cv_accuracy,
    test_accuracy, test_f1_macro."""
    data = summary.sort_values("test_accuracy")
    cols = [("train_accuracy", "Train accuracy", "#cfd8e3"),
            ("cv_accuracy", "5-fold CV accuracy", GREY),
            ("test_accuracy", "Test accuracy", MAIN_COLOR),
            ("test_f1_macro", "Test macro F1", "#00b894")]
    fig, ax = plt.subplots(figsize=(10, 5))
    y = np.arange(len(data))
    h = 0.2
    for i, (col, label, color) in enumerate(cols):
        ax.barh(y + (1.5 - i) * h, data[col], height=h, color=color, label=label)
    for j, v in enumerate(data["test_accuracy"]):
        ax.text(v + 0.005, j - 0.5 * h, f"{v:.3f}", va="center", fontsize=8.5,
                fontweight="bold")
    ax.set_yticks(y, data.index)
    ax.set_xlim(0.5, 1.04)
    ax.set_xlabel("Score")
    ax.set_title("Final comparison of the tuned models")
    ax.legend(loc="lower right", fontsize=8.5)
    return save(fig, name)


def plot_feature_importance(importances, title, name, top=15):
    data = importances.sort_values(key=abs).tail(top)
    fig, ax = plt.subplots(figsize=(8, 0.33 * len(data) + 1.4))
    colors = [MAIN_COLOR if v >= 0 else "#f47230" for v in data]
    ax.barh(data.index, data.values, color=colors)
    ax.axvline(0, color="#555555", lw=0.8)
    ax.set_title(title)
    return save(fig, name)


def plot_per_class_f1(f1_table, name="22_per_class_f1.png"):
    """f1_table: DataFrame indexed by model, columns = class names."""
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(f1_table))
    w = 0.26
    for i, cls in enumerate(CLASS_NAMES):
        ax.bar(x + (i - 1) * w, f1_table[cls], width=w, color=CLASS_COLORS[cls], label=cls)
    ax.set_xticks(x, f1_table.index)
    ax.set_ylim(0, 1.18)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    for i, model in enumerate(f1_table.index):
        for j, cls in enumerate(CLASS_NAMES):
            ax.text(i + (j - 1) * w, f1_table.loc[model, cls] + 0.01,
                    f"{f1_table.loc[model, cls]:.2f}", ha="center", fontsize=7.5)
    ax.set_ylabel("F1-score on the test set")
    ax.set_title("F1-score of every class on the test set")
    ax.legend(title="Class", loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    return save(fig, name)
