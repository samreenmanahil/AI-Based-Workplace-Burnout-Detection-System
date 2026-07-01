import os
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from joblib import dump
from xgboost import XGBClassifier

from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay,
)


X_TRAIN_PATH = os.path.join("outputs", "X_train_smote.csv")
Y_TRAIN_PATH = os.path.join("outputs", "y_train_smote.csv")
X_TEST_PATH = os.path.join("outputs", "X_test_encoded.csv")
Y_TEST_PATH = os.path.join("outputs", "y_test.csv")

MODEL_PATH = os.path.join("models", "xgboost_model.joblib")
RESULT_PATH = os.path.join("outputs", "xgboost_results.txt")
ROC_PATH = os.path.join("outputs", "xgboost_roc_curve.png")
FEATURE_IMPORTANCE_PATH = os.path.join("outputs", "xgboost_feature_importance.csv")


def load_data():
    print("\nLoading training and testing data...")

    X_train = pd.read_csv(X_TRAIN_PATH)
    y_train = pd.read_csv(Y_TRAIN_PATH).squeeze()

    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH).squeeze()

    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_test :", X_test.shape)
    print("y_test :", y_test.shape)

    return X_train, X_test, y_train, y_test


def build_model():
    return XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )


def run_cross_validation(model, X_train, y_train):
    print("\nStarting 5-Fold Cross Validation...")

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    cv_results = {
        "CV Accuracy": scores["test_accuracy"].mean(),
        "CV Precision": scores["test_precision"].mean(),
        "CV Recall": scores["test_recall"].mean(),
        "CV F1": scores["test_f1"].mean(),
        "CV ROC-AUC": scores["test_roc_auc"].mean()
    }

    print("\nCross Validation Results:")
    for metric, value in cv_results.items():
        print(f"{metric}: {value:.4f}")

    return cv_results


def evaluate_model(model, X_test, y_test):
    print("\nEvaluating XGBoost on untouched test set...")

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    test_results = {
        "Test Accuracy": accuracy_score(y_test, y_pred),
        "Test Precision": precision_score(y_test, y_pred),
        "Test Recall": recall_score(y_test, y_pred),
        "Test F1": f1_score(y_test, y_pred),
        "Test ROC-AUC": roc_auc_score(y_test, y_prob)
    }

    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print("\nTest Results:")
    for metric, value in test_results.items():
        print(f"{metric}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(report)

    return test_results, cm, report


def save_roc_curve(model, X_test, y_test):
    RocCurveDisplay.from_estimator(model, X_test, y_test)
    plt.title("XGBoost ROC Curve")
    plt.savefig(ROC_PATH, bbox_inches="tight")
    plt.close()

    print("ROC curve saved to:", ROC_PATH)


def save_feature_importance(model, feature_names):
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    importance_df.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    print("Feature importance saved to:", FEATURE_IMPORTANCE_PATH)


def save_results(cv_results, test_results, cm, report):
    with open(RESULT_PATH, "w") as f:
        f.write("XGBOOST MODEL RESULTS\n")
        f.write("=====================\n\n")

        f.write("5-Fold Cross Validation Results\n")
        f.write("--------------------------------\n")
        for metric, value in cv_results.items():
            f.write(f"{metric}: {value:.4f}\n")

        f.write("\nFinal Test Set Results\n")
        f.write("----------------------\n")
        for metric, value in test_results.items():
            f.write(f"{metric}: {value:.4f}\n")

        f.write("\nConfusion Matrix\n")
        f.write("----------------\n")
        f.write(str(cm))

        f.write("\n\nClassification Report\n")
        f.write("---------------------\n")
        f.write(report)

    print("Results saved to:", RESULT_PATH)


def train_xgboost():
    print("=" * 70)
    print("STEP: XGBOOST TRAINING")
    print("=" * 70)

    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    X_train, X_test, y_train, y_test = load_data()

    model = build_model()

    cv_results = run_cross_validation(model, X_train, y_train)

    print("\nTraining final XGBoost model...")
    model.fit(X_train, y_train)

    test_results, cm, report = evaluate_model(model, X_test, y_test)

    dump(model, MODEL_PATH)
    print("\nModel saved to:", MODEL_PATH)

    save_roc_curve(model, X_test, y_test)
    save_feature_importance(model, X_train.columns)
    save_results(cv_results, test_results, cm, report)

    print("\nXGBoost training completed successfully.")
    print("=" * 70)

    return model


if __name__ == "__main__":
    train_xgboost()