# Student Achievement Level Classification - Team 2000

Predicts a student's final-exam achievement level (**Low / Medium / High**) from 20 learning factors.

**Best model:** Logistic Regression - **97.1% test accuracy, 0.969 macro F1** (see `report/`).

## Folder structure
| Path | Content |
|---|---|
| `main.py` | runs the whole project end to end |
| `notebook/Student_Achievement_Classification.ipynb` | the same steps with outputs and explanations |
| `src/config.py` | paths, seed, column groups, category orders |
| `src/Pre_processing.py` | loading, invalid-value check, cleaning, imputation, encoding, feature engineering |
| `src/visualization.py` | every figure (saved in `figures/`) |
| `src/feature_selection.py` | filter methods + genetic algorithm for feature selection |
| `src/modeling.py` | models, hyperparameter grids, cross validation, evaluation, saving |
| `data/` | the provided train / test CSV files |
| `figures/` | the 24 figures used in the report |
| `models/` | trained models (`joblib`) |
| `metrics/` | `<model>_metrics.json` (all metrics + seed + split sizes) and `summary.csv` |
| `report/` | the project report (PDF) |

## How to run
```bash
pip install -r requirements.txt
python main.py                      # ~4 minutes on a laptop CPU
```
Python version: **3.13.18**. Random seed: **42** (results are reproducible).

## Load a saved model
```python
import joblib, json, sys
sys.path.insert(0, "src")                 # run from the project folder
from Pre_processing import load_data, Preprocessor
model = joblib.load("models/logistic_regression.joblib")
features = json.load(open("metrics/logistic_regression_metrics.json"))["features"]
train, test = load_data()
prep = Preprocessor().fit(train)
X_test, y_test = prep.transform(test)
print(model.score(X_test[features], y_test))   # 0.9707
```

## Results (test set, 991 students)
| Model | Test accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | 0.971 | 0.969 |
| SVM (linear) | 0.968 | 0.966 |
| Random Forest | 0.853 | 0.841 |
| KNN | 0.829 | 0.817 |
| Decision Tree | 0.783 | 0.773 |
