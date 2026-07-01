import os
import re
import shutil
import pandas as pd


RF_RESULTS_PATH = os.path.join("outputs", "random_forest_results.txt")
XGB_RESULTS_PATH = os.path.join("outputs", "xgboost_results.txt")

COMPARISON_PATH = os.path.join("outputs", "model_comparison.csv")
BEST_MODEL_PATH = os.path.join("models", "best_model.joblib")


def extract_metric(text, metric_name):
    pattern = rf"{metric_name}:\s*([0-9.]+)"
    match = re.search(pattern, text)

    if match:
        return float(match.group(1))

    return None


def read_results(file_path):
    with open(file_path, "r") as file:
        text = file.read()

    return {
        "Accuracy": extract_metric(text, "Test Accuracy"),
        "Precision": extract_metric(text, "Test Precision"),
        "Recall": extract_metric(text, "Test Recall"),
        "F1 Score": extract_metric(text, "Test F1"),
        "ROC-AUC": extract_metric(text, "Test ROC-AUC"),
    }


def compare_models():
    rf_results = read_results(RF_RESULTS_PATH)
    xgb_results = read_results(XGB_RESULTS_PATH)

    comparison_df = pd.DataFrame([
        {"Model": "Random Forest", **rf_results},
        {"Model": "XGBoost", **xgb_results}
    ])

    print("\nMODEL COMPARISON")
    print(comparison_df)

    comparison_df.to_csv(COMPARISON_PATH, index=False)

    # Best model based on F1 Score
    best_row = comparison_df.sort_values(
        by="F1 Score",
        ascending=False
    ).iloc[0]

    best_model_name = best_row["Model"]

    if best_model_name == "Random Forest":
        source_model_path = os.path.join("models", "random_forest_model.joblib")
    else:
        source_model_path = os.path.join("models", "xgboost_model.joblib")

    shutil.copy(source_model_path, BEST_MODEL_PATH)

    print("\nBest Model Selected:", best_model_name)
    print("Selection Metric: F1 Score")
    print("Comparison saved to:", COMPARISON_PATH)
    print("Best model saved to:", BEST_MODEL_PATH)


if __name__ == "__main__":
    compare_models()