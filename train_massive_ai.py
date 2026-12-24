import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, top_k_accuracy_score, f1_score

def train_massive_model():
    print("[1/3] Loading processed massive dataset...")
    df = pd.read_pickle("processed_massive_data.pkl")
    feature_names = [c for c in df.columns if c != "disease"]
    X = df[feature_names].values
    y_raw = df["disease"].values

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    num_classes = len(le.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )
    print(f"[2/3] Training Regularized LightGBM on {len(X_train):,} records across {num_classes} conditions...")

    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=num_classes,
        n_estimators=45,
        learning_rate=0.06,
        num_leaves=15,
        min_child_samples=25,
        reg_alpha=1.0,
        reg_lambda=5.0,
        max_bin=15,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        n_jobs=-1,
        random_state=42,
        verbose=-1
    )

    model.fit(X_train, y_train)

    print("[3/3] Evaluating Real-World Generalization Metrics...")
    y_proba = model.predict_proba(X_test)
    # Guard against any rare numerical NaN
    y_proba = np.nan_to_num(y_proba, nan=0.0)
    y_pred = np.argmax(y_proba, axis=1)

    top1 = accuracy_score(y_test, y_pred)
    top3 = top_k_accuracy_score(y_test, y_proba, k=3)
    top5 = top_k_accuracy_score(y_test, y_proba, k=5)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print(f"\n==========================================")
    print(f"Total Conditions Modeled : {num_classes}")
    print(f"Test Top-1 Accuracy      : {top1:.2%}")
    print(f"Test Top-3 Accuracy      : {top3:.2%}")
    print(f"Test Top-5 Accuracy      : {top5:.2%}")
    print(f"Test Macro F1-Score      : {macro_f1:.4f}")
    print(f"==========================================\n")

    joblib.dump(model, "massive_lgbm_model.joblib")
    joblib.dump(le, "massive_label_encoder.joblib")
    joblib.dump(feature_names, "massive_features.joblib")
    print("[SUCCESS] Saved stabilized production AI artifacts!")

if __name__ == "__main__":
    train_massive_model()
