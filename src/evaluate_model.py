"""
evaluate_model.py
-----------------
Loads the saved best model and evaluates its performance
on the test set using various metrics and visualizations.
"""

import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from data_preprocessing import preprocess_pipeline


def evaluate_model(model_path: str, data_path: str):
    """Load model and evaluate performance on test data."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"❌ Model not found at: {model_path}")

    print(f"📦 Loading best model from: {model_path}")
    model = joblib.load(model_path)

    # Run preprocessing to get test data
    X_train, X_test, y_train, y_test = preprocess_pipeline(data_path)

    print("\n🚀 Evaluating model performance...")
    y_pred = model.predict(X_test)

    # Calculate metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\n==================================================")
    print("📊 Evaluation Metrics")
    print("==================================================")
    print(f"✅ Accuracy : {acc * 100:.2f}%")
    print(f"🎯 Precision: {prec * 100:.2f}%")
    print(f"🔁 Recall   : {rec * 100:.2f}%")
    print(f"🏆 F1-Score : {f1 * 100:.2f}%")

    # Classification Report
    print("\nDetailed Classification Report:\n")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Churn", "Churn"],
                yticklabels=["No Churn", "Churn"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    # Save figure
    output_path = "results/confusion_matrix.png"
    os.makedirs("results", exist_ok=True)
    plt.savefig(output_path)
    print(f"\n🖼️ Confusion matrix saved at: {output_path}")
    plt.close()

    print("\n==================================================")
    print("✅ MODEL EVALUATION COMPLETED SUCCESSFULLY!")
    print("==================================================")
    return acc, prec, rec, f1


if __name__ == "__main__":
    MODEL_PATH = r"D:\Customer_Churn_Prediction\models\best_model.pkl"
    DATA_PATH = r"D:\Customer_Churn_Prediction\data\raw\WA_Fn-UseC_-Telco-Customer-Churn.csv"

    evaluate_model(MODEL_PATH, DATA_PATH)
