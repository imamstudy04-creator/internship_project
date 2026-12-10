"""Train and evaluate educational models on the supplied synthetic dataset."""
from pathlib import Path
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, ConfusionMatrixDisplay)
from sklearn.model_selection import cross_val_score, train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "teen_mental_health_dataset.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
TARGET = "wellness_risk_category"
warnings.filterwarnings("ignore", category=FutureWarning)


def main():
    MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    print(f"Dataset: {df.shape}; missing cells: {int(df.isna().sum().sum())}; duplicates: {int(df.duplicated().sum())}")
    print("Target distribution:\n", df[TARGET].value_counts(normalize=True).round(3))
    X = df.drop(columns=[TARGET, "record_id"], errors="ignore")
    y = df[TARGET].astype(str)
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    prep = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                   ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1200, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=4, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=250, min_samples_leaf=2, class_weight="balanced_subsample", random_state=42, n_jobs=-1),
    }
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.22, random_state=42, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}; pipes = {}
    for name, estimator in candidates.items():
        pipe = Pipeline([("preprocess", prep), ("model", estimator)])
        scores = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="f1_macro", n_jobs=-1)
        pipe.fit(Xtr, ytr); pred = pipe.predict(Xte)
        pipes[name] = pipe
        results[name] = {"accuracy": float(accuracy_score(yte,pred)), "precision_macro": float(precision_score(yte,pred,average="macro",zero_division=0)),
          "recall_macro": float(recall_score(yte,pred,average="macro",zero_division=0)), "f1_macro": float(f1_score(yte,pred,average="macro")),
          "cv_f1_macro_mean": float(scores.mean()), "cv_f1_macro_std": float(scores.std()),
          "classification_report": classification_report(yte,pred,output_dict=True,zero_division=0)}
    best_name = max(results, key=lambda n: (results[n]["f1_macro"], results[n]["cv_f1_macro_mean"]))
    best = pipes[best_name]
    joblib.dump(best, MODELS / "best_model_pipeline.pkl")
    metrics = {"best_model": best_name, "target": TARGET, "dataset_rows": len(df), "dataset_columns": len(df.columns),
      "synthetic_data_notice": "Synthetic educational data only; performance does not establish real-world validity or diagnose a condition.",
      "features": X.columns.tolist(), "class_labels": sorted(y.unique()), "models": results}
    (MODELS / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pred = best.predict(Xte)
    fig, ax = plt.subplots(figsize=(6,5)); ConfusionMatrixDisplay.from_predictions(yte,pred,ax=ax,cmap="Purples",colorbar=False); ax.set_title(f"{best_name} · held-out set"); fig.tight_layout(); fig.savefig(REPORTS/"confusion_matrix.png",dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,4)); names=list(results); vals=[results[n]["f1_macro"] for n in names]; ax.bar(names,vals,color=["#a98aff","#7962df","#4ccbb0"]); ax.set_ylim(0,1); ax.set_ylabel("Macro F1"); ax.set_title("Held-out model comparison"); fig.tight_layout(); fig.savefig(REPORTS/"model_comparison.png",dpi=160); plt.close(fig)
    model = best.named_steps["model"]
    try:
        names = best.named_steps["preprocess"].get_feature_names_out()
        importance = np.mean(np.abs(model.coef_),axis=0) if hasattr(model,"coef_") else model.feature_importances_
        order=np.argsort(importance)[::-1][:20]
        (MODELS/"feature_importance.json").write_text(json.dumps([{"feature":str(names[i]),"importance":float(importance[i])} for i in order],indent=2),encoding="utf-8")
    except Exception: pass
    print(f"Selected {best_name}; held-out macro F1={results[best_name]['f1_macro']:.3f}; saved model and reports.")

if __name__ == "__main__": main()
