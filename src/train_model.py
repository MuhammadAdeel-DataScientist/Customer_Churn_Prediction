"""
train_model.py
--------------
Trains multiple classification models on preprocessed telecom churn data,
evaluates their performance, and saves the best model as a .pkl file.
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
from src.data_preprocessing import preprocess_pipeline


def train_and_save_models(data_path: str):
    """Train all models and save the best one."""
    # Preprocess data
    X_train, X_test, y_train, y_test = preprocess_pipeline(data_path)

    print("\n🚀 Training models...\n")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(),
        "KNeighbours": KNeighborsClassifier(),
        "SVM": SVC(),
        "AdaBoost": AdaBoostClassifier(),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="logloss"),
    }

    results = []
    best_model = None
    best_acc = 0

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        results.append((name, acc))

        print(f"{name:<20} Accuracy: {acc*100:.2f}%")

        # Save best model
        if acc > best_acc:
            best_acc = acc
            best_model = model

    results_df = pd.DataFrame(results, columns=["Model", "Accuracy"])
    results_df = results_df.sort_values(by="Accuracy", ascending=False)

    print("\n✅ Training completed.")
    print("\nModel Performance Summary:")
    print(results_df)

    # Save best model automatically here
    save_model(best_model)

    return best_model, results_df


def save_model(model, save_path="models/best_model.pkl"):
    """Save trained model to a pickle file."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(model, f)
    print(f"\n💾 Best model saved at: {save_path}")


def train_pipeline(data_path):
    """Full training pipeline — preprocess + train + save best model."""
    best_model, results_df = train_and_save_models(data_path)
    return results_df


if __name__ == "__main__":
    DATA_PATH = r"D:\Customer_Churn_Prediction\data\raw\WA_Fn-UseC_-Telco-Customer-Churn.csv"
    results = train_pipeline(DATA_PATH)

    print("\n" + "="*60)
    print("🏁 MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(results)
    print("="*60)
