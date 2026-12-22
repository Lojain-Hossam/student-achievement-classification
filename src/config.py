"""
config.py
---------
One place for every constant used by the project: file paths, the random seed,
the column groups and the meaning (order) of every categorical value.
All other scripts import from here, so changing a setting here changes it everywhere.
"""
import os

# ---------------------------------------------------------------- paths
# The project root is the folder that contains "src", "data", "figures", ...
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data")
FIGURES_DIR = os.path.join(ROOT_DIR, "figures")
MODELS_DIR = os.path.join(ROOT_DIR, "models")
METRICS_DIR = os.path.join(ROOT_DIR, "metrics")

TRAIN_FILE = os.path.join(DATA_DIR, "achievement_train_data.csv")
TEST_FILE = os.path.join(DATA_DIR, "achievement_test_data.csv")

# ---------------------------------------------------------------- reproducibility
SEED = 42          # used by every random step (CV folds, models, genetic algorithm)
CV_FOLDS = 5       # K in K-Fold cross validation

# ---------------------------------------------------------------- target
TARGET = "Achievement_Level"
CLASS_NAMES = ["Low", "Medium", "High"]                 # natural order of the classes
TARGET_MAPPING = {"Low": 0, "Medium": 1, "High": 2}     # encoded target

# ---------------------------------------------------------------- column groups
NUMERIC_COLS = ["Hours_Studied", "Attendance", "Sleep_Hours", "Previous_Scores",
                "Tutoring_Sessions", "Physical_Activity"]

# Valid range of every numeric column, taken from the project description.
# Any value outside its range is an "invalid entry" and is treated as missing.
VALID_RANGES = {
    "Hours_Studied": (0, 44),
    "Attendance": (0, 100),
    "Sleep_Hours": (4, 10),
    "Previous_Scores": (50, 100),
    "Tutoring_Sessions": (0, 8),
    "Physical_Activity": (0, 6),
}

# Ordinal columns: the categories HAVE an order, so we map them to 0, 1, 2
# in that order (LabelEncoder would sort them alphabetically: High=0, Low=1, Medium=2,
# which destroys the order - see the report, section "Encoding").
LEVEL = {"Low": 0, "Medium": 1, "High": 2}
ORDINAL_MAPPINGS = {
    "Parental_Involvement": LEVEL,
    "Access_to_Resources": LEVEL,
    "Motivation_Level": LEVEL,
    "Family_Income": LEVEL,
    "Teacher_Quality": LEVEL,
    "Peer_Influence": {"Negative": 0, "Neutral": 1, "Positive": 2},
    "Parental_Education_Level": {"High School": 0, "College": 1, "Postgraduate": 2},
    "Distance_from_Home": {"Near": 0, "Moderate": 1, "Far": 2},
}

# Binary columns: two values -> 0 / 1
BINARY_MAPPINGS = {
    "Extracurricular_Activities": {"No": 0, "Yes": 1},
    "Internet_Access": {"No": 0, "Yes": 1},
    "School_Type": {"Public": 0, "Private": 1},
    "Learning_Disabilities": {"No": 0, "Yes": 1},
    "Gender": {"Female": 0, "Male": 1},
}

# Nominal column: no order between the values -> One-Hot encoding
NOMINAL_COLS = ["Commute_Mode"]
NOMINAL_CATEGORIES = {"Commute_Mode": ["Walk", "Bicycle", "Bus", "Car"]}

CATEGORICAL_COLS = list(ORDINAL_MAPPINGS) + list(BINARY_MAPPINGS) + NOMINAL_COLS

# ---------------------------------------------------------------- plotting
# Validated colour-blind-safe colours, one fixed colour per class.
CLASS_COLORS = {"Low": "#f47230", "Medium": "#257de0", "High": "#00b894"}
MAIN_COLOR = "#257de0"      # single-series charts
GREY = "#9c9c9c"
