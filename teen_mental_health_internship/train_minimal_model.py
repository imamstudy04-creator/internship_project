"""Train the compact ten-input educational wellness classifier."""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT=Path(__file__).resolve().parent
FEATURES=["age","sleep_hours_per_night","sleep_quality_1_to_5","screen_time_hours_per_day","physical_activity_hours_per_week","academic_stress_1_to_5","family_support_1_to_5","friend_support_1_to_5","anxiety_frequency","self_rated_mood_1_to_10"]
TARGET="wellness_risk_category"

def train():
    data=pd.read_csv(ROOT/"dataset"/"teen_mental_health_dataset.csv")
    X=data[FEATURES].copy(); y=data[TARGET].astype(str); numeric=X.select_dtypes(include=np.number).columns.tolist(); categorical=[c for c in FEATURES if c not in numeric]
    prep=ColumnTransformer([("numbers",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),numeric),
                            ("categories",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),categorical)])
    estimators={"Logistic Regression":LogisticRegression(max_iter=1000,class_weight="balanced"),
                "Decision Tree":DecisionTreeClassifier(max_depth=8,min_samples_leaf=4,class_weight="balanced",random_state=42),
                "Random Forest":RandomForestClassifier(n_estimators=200,min_samples_leaf=2,class_weight="balanced_subsample",random_state=42,n_jobs=-1)}
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.22,stratify=y,random_state=42)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42); pipelines={}; results={}
    for name,est in estimators.items():
        pipe=Pipeline([("preprocess",prep),("model",est)])
        cv_scores=cross_val_score(pipe,X_train,y_train,cv=cv,scoring="f1_macro",n_jobs=-1)
        pipe.fit(X_train,y_train); pred=pipe.predict(X_test); pipelines[name]=pipe
        results[name]={"accuracy":float(accuracy_score(y_test,pred)),"precision_macro":float(precision_score(y_test,pred,average="macro",zero_division=0)),
                       "recall_macro":float(recall_score(y_test,pred,average="macro",zero_division=0)),"f1_macro":float(f1_score(y_test,pred,average="macro")),
                       "cv_f1_macro_mean":float(cv_scores.mean()),"cv_f1_macro_std":float(cv_scores.std()),"classification_report":classification_report(y_test,pred,output_dict=True,zero_division=0)}
    winner=max(results,key=lambda name:(results[name]["f1_macro"],results[name]["cv_f1_macro_mean"]))
    best=pipelines[winner]; test_pred=best.predict(X_test); classes=best.classes_.tolist()
    out=ROOT/"models"; out.mkdir(exist_ok=True)
    joblib.dump(best,out/"minimal_input_model.pkl")
    metrics={"best_model":winner,"features":FEATURES,"class_labels":classes,"dataset_rows":len(data),"dataset_columns":len(data.columns),
             "synthetic_data_notice":"Synthetic educational data only. This output is not clinically validated and is not a diagnosis.",
             "models":results,"confusion_matrix":{"labels":classes,"matrix":confusion_matrix(y_test,test_pred,labels=classes).tolist()}}
    (out/"minimal_model_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    model=best.named_steps["model"]
    names=best.named_steps["preprocess"].get_feature_names_out()
    importance=np.mean(np.abs(model.coef_),axis=0) if hasattr(model,"coef_") else model.feature_importances_
    top=np.argsort(importance)[::-1][:20]
    (out/"minimal_feature_importance.json").write_text(json.dumps([{"feature":str(names[i]),"importance":float(importance[i])} for i in top],indent=2),encoding="utf-8")
    print(f"Minimal model: {winner}; held-out macro F1={results[winner]['f1_macro']:.3f}; features={len(FEATURES)}")
    return metrics

if __name__=="__main__": train()
