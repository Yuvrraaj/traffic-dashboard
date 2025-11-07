# --------------------------------------------------------------
#  Indian_Traffic_Violations – FINAL FIXED (All 4 Targets Work)
# --------------------------------------------------------------
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, accuracy_score, f1_score, roc_auc_score
import xgboost as xgb
import warnings, joblib, json, datetime
import matplotlib.pyplot as plt

# Optional packages
try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False

try:
    import optuna
    from tqdm import tqdm
    OPTUNA_AVAILABLE = True
except Exception:
    OPTUNA_AVAILABLE = False

try:
    from imblearn.over_sampling import SMOTE
    IMBLEARN_AVAILABLE = True
except Exception:
    IMBLEARN_AVAILABLE = False

warnings.filterwarnings('ignore')

# ------------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------------
csv_path = Path("Indian_Traffic_Violations.csv")
if not csv_path.exists():
    raise FileNotFoundError(f"CSV not found: {csv_path}")

df = pd.read_csv(csv_path)
print(f"Loaded {len(df):,} rows × {len(df.columns)} columns")

# ------------------------------------------------------------------
# 2. (optional) numeric cleaning removed - keep original types for parsing
# ------------------------------------------------------------------

# ------------------------------------------------------------------
# 3. BASIC CLEANING
# ------------------------------------------------------------------
drop_cols = ["Violation_ID", "Officer_ID", "Comments"]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])

# Parse datetime
df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d", errors='coerce')
df["Time"] = pd.to_datetime(df["Time"], format="%H:%M", errors='coerce').dt.time

# Extract time features
df["Hour"] = pd.to_datetime(df["Time"].astype(str), format="%H:%M:%S", errors="coerce").dt.hour
df["IsNight"] = df["Hour"].apply(lambda h: 1 if pd.isna(h) else (1 if h < 6 or h >= 20 else 0))

# ------------------------------------------------------------------
# 4. TARGET SELECTION – UNCOMMENT ONE
# ------------------------------------------------------------------
# A) Fine_Amount (regression)
# target = "Fine_Amount"
# task   = "regression"

# B) Fine_Paid
# df["Fine_Paid"] = df["Fine_Paid"].map({"Yes":1, "No":0, "Not Paid":0})
# target = "Fine_Paid"
# task   = "binary"

# C) Towed
# df["Towed"] = df["Towed"].map({"Yes":1, "No":0})
# target = "Towed"
# task   = "binary"

# D) Court_Appearance_Required
df["Court_Appearance_Required"] = df["Court_Appearance_Required"].map({"Yes":1, "No":0})
target = "Court_Appearance_Required"
task   = "binary"

# Map target
if task == "binary":
    # Convert textual labels to numeric but preserve existing 0/1 values
    df[target] = df[target].replace({"Yes": 1, "No": 0})

    # Identify rows that are not 0/1 after replacement
    invalid_mask = ~df[target].isin([0, 1])
    if invalid_mask.any():
        invalid_vals = df.loc[invalid_mask, target].unique().tolist()
        n_invalid = int(invalid_mask.sum())
        print(f"Found {n_invalid} rows with unmapped target values for '{target}': {invalid_vals}. Dropping those rows.")
        df = df.loc[~invalid_mask].copy()

    # Ensure integer dtype
    df[target] = df[target].astype(int)

y = df[target].copy()
X = df.drop(columns=[target])

# ------------------------------------------------------------------
# 5. DROP LEAKY COLUMNS (critical!)
# ------------------------------------------------------------------
leak_cols = ["Fine_Amount", "Fine_Paid", "Towed", "Court_Appearance_Required"]
leak_cols = [c for c in leak_cols if c in X.columns and c != target]
if leak_cols:
    print(f"Dropping leaky columns: {leak_cols}")
    X = X.drop(columns=leak_cols)

# ------------------------------------------------------------------
# 6. FEATURE ENGINEERING
# ------------------------------------------------------------------
cat_cols = X.select_dtypes(include="object").columns.tolist()
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

cat_cols = [c for c in cat_cols if c not in ["Date", "Time"]]
num_cols = [c for c in num_cols if c not in ["Date", "Time"]]

X["Speed_Excess"] = (X["Recorded_Speed"] - X["Speed_Limit"]).clip(lower=0)
X["Alcohol_Positive"] = (X["Alcohol_Level"] > 0).astype(int)

# Re-clean after engineering
X["Speed_Excess"] = pd.to_numeric(X["Speed_Excess"], errors='coerce').fillna(0)
X["Alcohol_Positive"] = pd.to_numeric(X["Alcohol_Positive"], errors='coerce').fillna(0)

# ------------------------------------------------------------------
# 7. LABEL ENCODE CATEGORICALS
# ------------------------------------------------------------------
le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    le_dict[col] = le

num_cols += ["Speed_Excess", "Alcohol_Positive", "IsNight"]

# ------------------------------------------------------------------
# 8. TRAIN / TEST SPLIT
# ------------------------------------------------------------------
split_date = "2030-01-01"
train_idx = X["Date"] < split_date
test_idx = ~train_idx
X_train, X_test = X[train_idx].copy(), X[test_idx].copy()
y_train, y_test = y[train_idx].copy(), y[test_idx].copy()

X_train = X_train.drop(columns=["Date", "Time"], errors="ignore")
X_test  = X_test.drop(columns=["Date", "Time"], errors="ignore")

print(f"Train: {len(X_train):,}  |  Test: {len(X_test):,}")

# ------------------------------------------------------------------
# 9. OPTUNA (AUC + scale_pos_weight + SMOTE)
# ------------------------------------------------------------------
def objective(trial):
    pos = (y_train == 1).sum()
    neg = (y_train == 0).sum()
    scale_pos_weight = neg / pos if pos > 0 else 1.0

    params = {
        "objective"       : "reg:squarederror" if task == "regression" else "binary:logistic",
        "eval_metric"     : "rmse" if task == "regression" else "auc",
        "eta"             : trial.suggest_float("eta", 0.01, 0.3, log=True),
        "max_depth"       : trial.suggest_int("max_depth", 3, 8),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "subsample"       : trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "lambda"          : trial.suggest_float("lambda", 1e-3, 10.0, log=True),
        "alpha"           : trial.suggest_float("alpha", 1e-3, 10.0, log=True),
        "scale_pos_weight": scale_pos_weight,
        "tree_method"     : "hist",
        "seed"            : 42,
    }

    tscv = TimeSeriesSplit(n_splits=5)
    scores = []

    for train_idx, val_idx in tscv.split(X_train):
        Xt, Xv = X_train.iloc[train_idx], X_train.iloc[val_idx]
        yt, yv = y_train.iloc[train_idx], y_train.iloc[val_idx]

        if task == "binary" and IMBLEARN_AVAILABLE and (yt == 1).sum() / len(yt) < 0.2:
            # Adjust k_neighbors to avoid errors when minority class is very small
            n_min = int(yt.value_counts().min())
            if n_min > 1:
                k = min(5, n_min - 1)
                try:
                    sm = SMOTE(random_state=42, k_neighbors=k)
                    Xt_res, yt_res = sm.fit_resample(Xt, yt)
                except Exception:
                    # fallback to no resampling if SMOTE fails
                    Xt_res, yt_res = Xt, yt
            else:
                # too few minority samples for SMOTE; skip resampling
                Xt_res, yt_res = Xt, yt
        else:
            Xt_res, yt_res = Xt, yt

        dtrain = xgb.DMatrix(Xt_res, label=yt_res)
        dval   = xgb.DMatrix(Xv, label=yv)

        bst = xgb.train(params, dtrain, num_boost_round=1000,
                        evals=[(dval, "val")], early_stopping_rounds=50,
                        verbose_eval=False)
        pred = bst.predict(dval)
        if task == "regression":
            scores.append(mean_absolute_error(yv, pred))
        else:
            scores.append(roc_auc_score(yv, pred))

    return np.mean(scores)

# Run Optuna
if OPTUNA_AVAILABLE:
    study = optuna.create_study(direction=("minimize" if task == "regression" else "maximize"))
    study.optimize(objective, n_trials=80, timeout=1800, show_progress_bar=True)
    best_params = study.best_params
    print("Best params:", best_params)
else:
    best_params = {"eta": 0.1, "max_depth": 6}

# ------------------------------------------------------------------
# 10. FINAL TRAINING
# ------------------------------------------------------------------
pos = (y_train == 1).sum()
neg = (y_train == 0).sum()
best_params.update({
    "objective"       : "reg:squarederror" if task == "regression" else "binary:logistic",
    "eval_metric"     : "rmse" if task == "regression" else "auc",
    "scale_pos_weight": (neg / pos) if (pos > 0 and task == "binary") else 1.0,
    "tree_method"     : "hist",
    "seed"            : 42,
})

dtrain = xgb.DMatrix(X_train, label=y_train)
dtest  = xgb.DMatrix(X_test,  label=y_test)

final_model = xgb.train(best_params, dtrain, num_boost_round=5000,
                        evals=[(dtest, "test")], early_stopping_rounds=100,
                        verbose_eval=False)

y_pred = final_model.predict(dtest)

# ------------------------------------------------------------------
# 11. EVALUATE
# ------------------------------------------------------------------
if task == "regression":
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(((y_test - y_pred)**2).mean())
    r2 = 1 - ((y_test - y_pred)**2).sum() / ((y_test - y_test.mean())**2).sum()
    print(f"MAE: {mae:.2f} | RMSE: {rmse:.2f} | R²: {r2:.4%}")
else:
    y_pred_bin = (y_pred > 0.5).astype(int)
    acc = accuracy_score(y_test, y_pred_bin)
    f1  = f1_score(y_test, y_pred_bin)
    auc = roc_auc_score(y_test, y_pred)
    print(f"Accuracy : {acc:.4%}")
    print(f"F1-score : {f1:.4%}")
    print(f"AUC      : {auc:.4%}")

# ------------------------------------------------------------------
# 12. SHAP (now works)
# ------------------------------------------------------------------
if SHAP_AVAILABLE:
    try:
        explainer = shap.TreeExplainer(final_model)
        sample = X_test.sample(min(1000, len(X_test)), random_state=42)

        # Sanitize sample: coerce any remaining string-like numerics (e.g. "[5E-1]") to floats
        sample_clean = sample.copy()
        for col in sample_clean.columns:
            # Work on object columns or mixed types
            if sample_clean[col].dtype == object or sample_clean[col].dtype == "string":
                # Remove surrounding brackets, whitespace and non-numeric characters except . - and e/E
                sample_clean[col] = sample_clean[col].astype(str).str.strip()
                sample_clean[col] = sample_clean[col].str.replace(r"^\[|\]$", "", regex=True)
                sample_clean[col] = sample_clean[col].str.replace(r"[^0-9eE+\-\.]", "", regex=True)
                sample_clean[col] = pd.to_numeric(sample_clean[col], errors="coerce")

        # For any remaining non-numeric columns, fill with 0 (SHAP needs numeric inputs)
        for col in sample_clean.columns:
            if not np.issubdtype(sample_clean[col].dtype, np.number):
                sample_clean[col] = pd.to_numeric(sample_clean[col], errors="coerce").fillna(0)
        sample_clean = sample_clean.fillna(0)

        shap_values = explainer.shap_values(sample_clean)
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, sample_clean, plot_type="bar", show=False)
        plt.savefig("shap_summary.png", dpi=300, bbox_inches="tight")
        plt.close()
        print("SHAP plot saved")
    except Exception as e:
        print("SHAP failed:", e)
else:
    print("Install shap to get explanations.")

# ------------------------------------------------------------------
# 13. SAVE (unique folder)
# ------------------------------------------------------------------
run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
out_dir = Path(f"traffic_model_output_{target}_{task}_{run_id}")
out_dir.mkdir(exist_ok=True)

joblib.dump(final_model, out_dir / "model.pkl")
joblib.dump(le_dict, out_dir / "encoders.pkl")
joblib.dump(X_train.columns.tolist(), out_dir / "features.pkl")

if Path("shap_summary.png").exists():
    Path("shap_summary.png").rename(out_dir / "shap_summary.png")

meta = {
    "target": target, "task": task,
    "train_rows": len(X_train), "test_rows": len(X_test),
    "metrics": {"accuracy": acc, "f1": f1, "auc": auc} if task == "binary" else {"mae": mae, "rmse": rmse, "r2": r2},
    "run_date": datetime.datetime.now().isoformat()
}
(out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

print(f"\nSaved to: {out_dir.resolve()}")